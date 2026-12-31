"""Solve the symmetric Dantzig LP using a feasible sparse D-trace starting point.

The D-trace objective is auxiliary. Only the LP primal/dual certificate in
the original units is returned to the classifier.
"""
from time import perf_counter
import numpy as np
from scipy import linalg
from scipy.optimize._highspy import _core as highs
from da_adapter import _active_path_step
from fast_dantzig import _Master, _largest, envelope_result


def _operator(x,a,b):
    ids=np.flatnonzero(np.any(x!=0,axis=0))
    if len(ids)>.75*len(a):
        z=(a@x)@b
    elif len(ids):
        z=(np.ascontiguousarray(a[:,ids])@x[np.ix_(ids,ids)])@np.ascontiguousarray(b[ids,:])
    else:
        return np.zeros_like(a)
    return (z+z.T)*.5


def _warm_seed(master, lam, warm, stop):
    # z_ij = w_ij * D_ij transforms the full entrywise L1 to ||z||_1.
    # The symmetric Hessian in z is K_ij,kl / w_kl on packed coordinates.
    i,j,w=master.i,master.j,master.weight
    def quadratic(ids,z):
        if perf_counter()>stop:raise TimeoutError
        d=np.zeros_like(master.s1)
        d[i[ids],j[ids]]=d[j[ids],i[ids]]=z/w[ids]
        return _operator(d,master.s1,master.s2)[i,j]
    def gram(ids):
        if perf_counter()>stop:raise TimeoutError
        # Bound temporary storage when there are thousands of active pixels.
        h=np.empty((len(ids),len(ids)))
        for k in range(0,len(ids),96):
            h[k:k+96]=master.block(ids[k:k+96],ids)/w[ids]
        return h
    initial=np.zeros(len(i)) if warm is None else warm[i,j]*w
    # This tighter auxiliary penalty absorbs its KKT feasibility tolerance.
    z,diag=_active_path_step(master.bvec,quadratic,gram,initial,
                             lam*(1-1e-6),min(1e-8,lam*1e-7),400)
    if z is None:return None
    d=np.zeros_like(master.s1)
    d[i,j]=d[j,i]=z/w
    return d


def _box_start(master, support, signs, penalty, state, stop):
    """Solve the square starting LP in bounded residual coordinates.

    For G x in [b-lambda,b+lambda], write G x=b-lambda s+2 lambda s q,
    where 0 <= q <= 1 and s=sign(G^{-T}cost). At q=0 all new objective
    coefficients are nonnegative. Generate only the violated rows x_i >= 0.
    The returned basis feeds the original LP, whose unrestricted certificate
    remains mandatory.
    """
    n=len(support)
    gram=np.empty((n,n),order='F')
    for k in range(0,n,96):
        gram[k:k+96]=master.block(support[k:k+96],support)*signs
    with np.errstate(over='ignore',invalid='ignore'):
        factor=linalg.lu_factor(gram,overwrite_a=True,check_finite=False)
        alpha=linalg.lu_solve(factor,master.weight[support],trans=1,check_finite=False)
        if not np.isfinite(alpha).all():return False
        orient=np.where(alpha<0,-1.,1.)
        x0=linalg.lu_solve(factor,master.bvec[support]-penalty*orient,check_finite=False)
        change=linalg.lu_solve(factor,np.diag(2*penalty*orient),
                               overwrite_b=True,check_finite=False)
    if not np.isfinite(x0).all() or not np.isfinite(change).all():return False
    lp=_Master(master.s1,master.s2).lp
    lp.setOptionValue('simplex_strategy',1)
    idx=np.arange(n,dtype=np.int32)
    lp.addCols(n,2*penalty*abs(alpha),np.zeros(n),np.ones(n),0,
               np.zeros(n+1,np.int32),np.empty(0,np.int32),np.empty(0))
    def add(ids):
        k=len(ids)
        lp.addRows(k,-x0[ids],np.full(k,np.inf),k*n,np.arange(k+1,dtype=np.int32)*n,
                   np.tile(idx,k),np.ascontiguousarray(change[ids]).ravel())
    seen=np.zeros(n,bool)
    previous=state.setdefault('box',{})
    active=previous.get('active',np.empty(0,np.int32))
    enum={int(v):v for v in highs.HighsBasisStatus.__members__.values()}
    if len(active):
        add(active)
        seen[active]=True
        basis=highs.HighsBasis()
        basis.col_status=[enum[int(v)] for v in previous['col_status']]
        basis.row_status=[enum[int(v)] for v in previous['row_status']]
        lp.setBasis(basis)
    while True:
        remain=stop-perf_counter()
        if remain<=0:return None
        lp.setOptionValue('time_limit',lp.getRunTime()+remain)
        lp.run()
        basis=lp.getBasis()
        cb=np.fromiter((int(z) for z in basis.col_status),np.int8)
        rb=np.fromiter((int(z) for z in basis.row_status),np.int8)
        if len(cb)==n and len(rb)==len(active):
            previous.update(active=active.copy(),col_status=cb,row_status=rb)
        if lp.getModelStatus()!=highs.HighsModelStatus.kOptimal:
            return None if lp.getModelStatus()==highs.HighsModelStatus.kTimeLimit else False
        x=x0+change@np.asarray(lp.getSolution().col_value)
        if not np.isfinite(x).all():return False
        missing=_largest(-x,~seen,1e-8,min(300,max(36,n//5)))
        if not len(missing):
            if x.min() < -2e-6 or not np.isin(cb,[0,1,2]).all():return False
            cs=np.ones(n,np.int8)
            cs[active[rb!=1]]=0
            rs=np.where(cb==1,1,2*((cb==2)==(orient>0))).astype(np.int8)
            if np.sum(cs==1)+np.sum(rs==1)!=n:return False
            state.update(col_status=cs,row_status=rs)
            return True
        add(missing)
        seen[missing]=True
        active=np.r_[active,missing]


def solve(a,b,lam,*,tol,warm=None,seconds=90,number=None,state=None):
    start=perf_counter()
    scale=max(np.max(abs(a)),np.max(abs(b)))
    if scale<=0:return None
    m=_Master(a/scale,b/scale)
    m.lp.setOptionValue('simplex_strategy',4)
    penalty=lam/scale
    if state is None:state={}
    i,j=m.i,m.j
    if 'support' not in state:
        try:
            seed=_warm_seed(m,penalty,None if warm is None else warm*scale,
                            start+max(3.,.55*seconds))
        except (TimeoutError,np.linalg.LinAlgError):
            return None
        if seed is None:return None
        support=np.flatnonzero(abs(seed[i,j])>1e-12)
        sign=np.sign(seed[i[support],j[support]])
        if not len(support):return None
        state.update(support=support.copy(),rows=support.copy(),cols=support.copy(),signs=sign.copy(),
                     col_status=np.ones(len(support),np.int8),
                     row_status=np.where(sign>0,0,2).astype(np.int8))
    support=state['support']
    row_ids=state['rows'];cols=state['cols'];sign=state['signs']
    capacity=5_000_000 if seconds<120 else 14_000_000
    if len(row_ids)*len(cols)>capacity:return None
    if (seconds>=120 and 750<=len(support)<=2600 and not state.get('box_done')
            and np.array_equal(row_ids,support) and np.array_equal(cols,support)):
        try:
            done=_box_start(m,support,sign,penalty,state,start+seconds)
        except (ValueError,linalg.LinAlgError):
            done=False
        if done is None:return None
        state.pop('box',None)
        state['box_done']=True
    m.rows=row_ids.copy();m.row_seen[row_ids]=True
    rows=len(support)
    m.lp.addRows(len(row_ids),m.bvec[row_ids]-penalty,m.bvec[row_ids]+penalty,0,
                 np.zeros(len(row_ids)+1,dtype=np.int32),np.empty(0,np.int32),np.empty(0))
    for chunk in range(0,len(cols),96):
        m.add_cols(cols[chunk:chunk+96],sign[chunk:chunk+96])
    basis=highs.HighsBasis()
    enum={int(v):v for v in highs.HighsBasisStatus.__members__.values()}
    basis.col_status=[enum[int(v)] for v in state['col_status']]
    basis.row_status=[enum[int(v)] for v in state['row_status']]
    m.lp.setBasis(basis)
    def save_basis():
        bb=m.lp.getBasis()
        if len(bb.row_status)==len(m.rows) and len(bb.col_status)==len(m.cols):
            state.update(rows=m.rows.copy(),cols=m.cols.copy(),signs=m.signs.copy(),
                         col_status=np.fromiter((int(v) for v in bb.col_status),np.int8),
                         row_status=np.fromiter((int(v) for v in bb.row_status),np.int8))
    for iteration in range(2000):
        budget=start+seconds-perf_counter()
        if budget<=0:
            save_basis()
            return None
        m.lp.setOptionValue('time_limit',m.lp.getRunTime()+budget)
        m.lp.run()
        if m.lp.getModelStatus()!=highs.HighsModelStatus.kOptimal:
            save_basis()
            return None
        sol=m.lp.getSolution()
        packed=np.bincount(m.cols,weights=np.asarray(sol.col_value)[m.native_cols]*m.signs,minlength=len(i))
        primal=np.zeros_like(m.s1)
        primal[i,j]=primal[j,i]=packed
        dual=np.zeros_like(m.s1)
        dual[i[m.rows],j[m.rows]]=dual[j[m.rows],i[m.rows]]=-np.asarray(sol.row_dual)/m.weight[m.rows]
        residual=(_operator(primal,m.s1,m.s2)-m.b)[i,j]
        grad=_operator(dual,m.s1,m.s2)[i,j]
        signs=np.sign(-grad)
        allowed=~m.col_seen[(signs<0).astype(int),np.arange(len(i))]
        count=min(50,max(10,rows//15))
        more_rows=_largest(abs(residual),~m.row_seen,penalty+1e-9,count)
        more_cols=_largest(abs(grad),allowed,1+1e-9,count)
        if not len(more_rows) and not len(more_cols):
            save_basis()
            return envelope_result(a,b,lam,primal/scale,dual/scale**2,tol,start,
                                   'pixel_Dtrace_seeded_LP',iteration)
        if (len(m.rows)+len(more_rows))*(len(m.cols)+len(more_cols))>capacity:
            save_basis()
            return None
        m.add_cols(more_cols,signs[more_cols])
        if len(more_rows):
            n,k=len(more_rows),len(m.cols)
            coeff=m.block(more_rows,m.cols)*m.signs
            rhs=m.bvec[more_rows]
            m.lp.addRows(n,rhs-penalty,rhs+penalty,n*k,np.arange(n+1,dtype=np.int32)*k,
                         np.tile(m.native_cols,n),coeff.ravel())
            m.rows=np.r_[m.rows,more_rows]
            m.row_seen[more_rows]=True
    return None
