"""Solve the original vector Dantzig problem as a single ranged-row LP."""
from time import perf_counter

import numpy as np
from scipy.optimize._highspy import _core as hi


def _ranged(sigma,delta,lam,seconds,algorithm):
    from solver import SolveResult
    start=perf_counter();n=len(delta)
    maximum=float(np.max(abs(delta)))
    lp=hi._Highs()
    for name,value in (("output_flag",False),("threads",1),("solver",algorithm),("presolve","off"),
                       ("time_limit",float(seconds)),("primal_feasibility_tolerance",1e-9),
                       ("dual_feasibility_tolerance",1e-9)):
        lp.setOptionValue(name,value)
    index=np.arange(2*n,dtype=np.int32)
    lp.addCols(2*n,np.ones(2*n),np.zeros(2*n),np.full(2*n,np.inf),0,
               np.zeros(2*n+1,dtype=np.int32),np.empty(0,np.int32),np.empty(0))
    matrix=np.ascontiguousarray(np.c_[sigma,-sigma])
    lp.addRows(n,delta-lam,delta+lam,matrix.size,
               np.arange(n+1,dtype=np.int32)*2*n,np.tile(index,n),matrix.ravel())
    lp.run()
    if lp.getModelStatus()==hi.HighsModelStatus.kNotset:
        hi._Highs.resetGlobalScheduler(True)
        lp.run()
    status=lp.getModelStatus()
    if status==hi.HighsModelStatus.kInfeasible:
        return SolveResult(np.full(n,np.nan),"lp_status_2",0,np.nan,np.nan,np.nan,maximum,
                           perf_counter()-start,metadata={"solver":"original_ranged_"+algorithm})
    if status!=hi.HighsModelStatus.kOptimal:return None
    sol=lp.getSolution();signed=np.asarray(sol.col_value);eta=np.asarray(sol.row_dual)
    beta=signed[:n]-signed[n:]
    corr=float(np.max(abs(sigma.T@eta)))
    lower=max(0.,float((delta@eta-lam*np.sum(abs(eta)))/max(1.,corr)))
    val=float(np.sum(abs(beta)));res=float(np.max(abs(sigma@beta-delta)))
    gap=max(0.,val-lower)/max(1.,val)
    if (not np.isfinite([val,res,gap,lower]).all() or gap>1e-6 or res-lam>1e-8*max(1.,maximum)):
        return None
    info=lp.getInfo()
    return SolveResult(beta,"optimal_lp",max(info.ipm_iteration_count,info.simplex_iteration_count),val,res,
                       max(0.,res-lam),maximum,perf_counter()-start,lower,gap,
                       {"dual_max":corr/max(1.,corr),"numerical_engine":"original_ranged_"+algorithm})


def install(module):
    if getattr(module,"_ranged_beta_installed",False):return
    native=module.solve_beta_lp
    def solve(sigma,mean_difference,lam,*,time_limit=120.):
        delta=np.asarray(mean_difference,dtype=float)
        maximum=float(np.max(abs(delta)))
        if lam>=maximum or lam<0:
            return native(sigma,delta,lam,time_limit=time_limit)
        if lam>=.19999999*maximum:
            initial=native(sigma,delta,lam,time_limit=time_limit)
            if initial.status=="optimal_lp":return initial
        sigma=(sigma+sigma.T)/2
        for alg in ("ipm","simplex"):
            out=_ranged(sigma,delta,lam,max(120.,time_limit),alg)
            if out is not None:return out
        return native(sigma,delta,lam,time_limit=max(time_limit,120.))
    module.solve_beta_lp=solve
    module._ranged_beta_installed=True
