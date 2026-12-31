"""Warm restricted LPs for the 400-dimensional QUADRO pilot precision matrix."""
import numpy as np
from scipy import optimize
from scipy.optimize._highspy import _core as hi
import warnings

import fast_methods


def _top(violation, present, threshold, limit):
    violation[present] = -np.inf
    selected = np.flatnonzero(violation > threshold)
    if len(selected) > limit:
        return selected[np.argpartition(violation[selected],-limit)[-limit:]]
    return selected


def _warm_column(s, target, j, penalty):
    """Grow the LP support until the full precision-column optimum is certified."""
    p = len(s)
    lp = hi._Highs()
    for name,val in (("output_flag",False),("threads",1),("presolve","off"),
                     ("solver","simplex"),("primal_feasibility_tolerance",1.e-9),
                     ("dual_feasibility_tolerance",1.e-9)):
        lp.setOptionValue(name,val)
    rows = np.empty(0,np.int32)
    cols = np.empty(0,np.int32)
    add_r = np.array([j],np.int32)
    add_c = add_r
    coef = np.zeros(p)
    dual = np.zeros(p)
    it = 0
    for step in range(40):
        nr,nc = len(add_r),len(add_c)
        if nr:
            values = np.repeat(s[np.ix_(add_r,cols)],2,axis=1)
            values[:,1::2] *= -1.
            lp.addRows(nr,target[add_r]-penalty,target[add_r]+penalty,values.size,
                       np.arange(nr+1,dtype=np.int32)*values.shape[1],
                       np.tile(np.arange(values.shape[1],dtype=np.int32),nr),values.ravel())
            rows = np.r_[rows,add_r]
        if nc:
            values = np.repeat(s[np.ix_(add_c,rows)],2,axis=0)
            values[1::2] *= -1.
            lp.addCols(2*nc,np.ones(2*nc),np.zeros(2*nc),np.full(2*nc,np.inf),values.size,
                       np.arange(2*nc+1,dtype=np.int32)*len(rows),
                       np.tile(np.arange(len(rows),dtype=np.int32),2*nc),values.ravel())
            cols = np.r_[cols,add_c]
        lp.run()
        if lp.getModelStatus()!=hi.HighsModelStatus.kOptimal:
            return None
        it += int(lp.getInfo().simplex_iteration_count)
        solution = lp.getSolution()
        split = np.asarray(solution.col_value)
        coef[cols] = split[::2]-split[1::2]
        dual[rows] = np.asarray(solution.row_dual)
        local = np.flatnonzero(coef)
        nonzero = np.flatnonzero(dual)
        primal = abs(s[:,local]@coef[local]-target)-penalty
        pricing = abs(s[:,nonzero]@dual[nonzero])-1.
        cap = min(20,max(6,len(rows)//4))
        add_r = _top(primal,rows,1.e-11,cap)
        add_c = _top(pricing,cols,1.e-11,cap)
        if not (len(add_r) or len(add_c)):
            if fast_methods._certified_unique(s,target,penalty,coef,dual):
                return coef,it
            return None
        add_c = np.union1d(add_c,np.setdiff1d(add_r,cols))
    return None


class CLIMEColumnUnresolved(RuntimeError):
    """Neither full LP solve produced an acceptable column."""


def _interior_column(s,target,j,penalty):
    # Change variables columnwise, leaving the original L1 objective and
    # two-sided covariance constraints intact. Verify on the original scale.
    p=len(s)
    scale=np.max(np.abs(s),axis=0)
    scale[scale==0]=1.
    block=s/scale
    signed=np.column_stack((block,-block))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",optimize.OptimizeWarning)
        result=optimize.linprog(np.tile(1./scale,2),A_ub=np.vstack((signed,-signed)),
                                b_ub=np.r_[target+penalty,-target+penalty],
                                bounds=(0,None),method="highs-ipm",
                                options=dict(threads=1,time_limit=90.,maxiter=10000,
                                             primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if result.success:
        coef=(result.x[:p]-result.x[p:])/scale
        marg=result.ineqlin.marginals
        dual=marg[:p]-marg[p:]
        dual/=max(1.,float(np.max(abs(s.T@dual))))
        lower=target@dual-penalty*np.sum(abs(dual))
        obj=np.sum(abs(coef))
        if np.max(abs(s@coef-target))<=penalty+2.e-7 and abs(obj-lower)<=2.e-7*max(1.,obj):
            return coef,int(result.nit),"full_interior_point"
    raise CLIMEColumnUnresolved(f"CLIME column {j}: no certified solution (IPM status {result.status})")


def clime_precision(s, penalty):
    p = len(s)
    ids = np.arange(p)
    precision = np.empty_like(s)
    iterations = 0
    routes = {}
    violation = 0.
    for j in range(p):
        target = np.zeros(p)
        target[j] = 1.
        solve = _warm_column(s,target,j,penalty)
        if solve is None:
            try:
                coef,count,route = fast_methods._clime_column(s,target,j,penalty,ids)
            except RuntimeError as exc:
                if not str(exc).startswith("CLIME column LP failed:"):
                    raise
                coef,count,route = _interior_column(s,target,j,penalty)
        else:
            coef,count = solve
            route = "certified_warm_restricted"
        precision[:,j] = coef
        iterations += count
        routes[route] = routes.get(route,0)+1
        violation = max(violation,float(np.max(abs(s@coef-target))-penalty))
    if violation > 2.e-7:
        raise ArithmeticError("Precision column failed the archived feasibility check")
    out = np.where(abs(precision)<=abs(precision.T),precision,precision.T)
    return .5*(out+out.T), dict(lambda_value=float(penalty),columns=p,
                                max_column_constraint_violation=violation,
                                lp_iterations=iterations,certified_column_routes=routes)
