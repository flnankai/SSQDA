"""Use a restricted D-trace minimizer to predict a face of the symmetric Dantzig LP."""
from time import perf_counter

import numpy as np
from scipy import sparse

from da_adapter import _restricted_solve
from fast_dantzig import _Master, solve


def _image(a, b, x):
    active = np.flatnonzero(np.any(x != 0, axis=1))
    if not len(active):
        return np.zeros_like(x)
    xb = sparse.csr_matrix(x[active]) @ b
    product = a[:,active] @ xb
    return .5*(product + product.T)


def fit(a,b,lam,*,warm=None,seconds=4.,tol=1e-6):
    """A face proposal never leaves this routine without a full LP certificate."""
    start=perf_counter()
    m=_Master(a,b)
    i,j,w=m.i,m.j,m.weight
    z=np.zeros(len(i)) if warm is None else np.asarray(warm[i,j]*w)
    if np.count_nonzero(z)>450:
        return None
    target=(a-b)[i,j]
    for step in range(10):
        x=np.zeros_like(a)
        x[i,j]=x[j,i]=z/w
        grad=(_image(a,b,x)-(a-b))[i,j]
        support=np.flatnonzero(z)
        violation=abs(grad)-lam
        violation[support]=0.
        if len(support) and (np.max(violation)<1e-6*max(1.,lam)
                             or perf_counter()-start>seconds*.5):
            # For a D-trace optimum each nonzero coefficient lies on a
            # binding Dantzig constraint. Only the approximate support of
            # this second seed is used to initialize the multiplier rows.
            return solve(a,b,lam,warm=x,dual_warm=x,tol=tol,
                         seconds=max(.2,seconds-(perf_counter()-start)),entry_cap=1000000)
        ids=np.flatnonzero(violation>max(1e-10,1e-8*lam))
        take=min(64,max(12,len(support)//2))
        if len(ids)>take:
            ids=ids[np.argpartition(violation[ids],-take)[-take:]]
        work=np.r_[support,ids]
        if len(work)>550 or not len(work):
            return None
        signs=np.r_[np.sign(z[support]),-np.sign(grad[ids])]
        # z=w*x uses an unweighted l1 penalty. In these coordinates the
        # D-trace Hessian on the working set is K_ij / w_j.
        h=m.block(work,work)/w[work]
        h*=signs[:,None]
        h*=signs
        mag=_restricted_solve(h,target[work]*signs,abs(z[work]),lam,1e-7*max(1.,lam))
        z.fill(0.)
        z[work]=signs*mag
    return None
