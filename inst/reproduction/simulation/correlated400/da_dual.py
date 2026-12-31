"""A semismooth Newton augmented-Lagrangian solver for singular D-trace Hessians."""
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, cg


def solve(s0, s1, c, penalty, tolerance, initial=None, observe=None, seconds=900.):
    """Minimize the original D-trace lasso and check all primal KKT coordinates.

    Factoring S0=U*D*U' and S1=V*E*V' reduces the smooth dual variable
    to rank(S0) by rank(S1). The dual feasible set is
    |C-U*Y*V'| <= penalty, and its quadratic has diagonal curvature 1/(D*E).
    """
    start = perf_counter()
    d,u = linalg.eigh(s0,check_finite=False)
    e,v = linalg.eigh(s1,check_finite=False)
    kd = d > len(c)*np.finfo(float).eps*d[-1]
    ke = e > len(c)*np.finfo(float).eps*e[-1]
    u = np.ascontiguousarray(u[:,kd])
    v = np.ascontiguousarray(v[:,ke])
    r = np.outer(d[kd],e[ke])
    h = 1./r
    u2, v2 = u*u, v*v
    z = np.zeros_like(c) if initial is None else initial.copy()
    y = r*((u.T@z)@v)
    sigma = 4.
    previous = np.inf
    def project(y): return (u@y)@v.T
    def transpose(x): return (u.T@x)@v
    def norm(x): return float(np.linalg.norm(x))
    for outer in range(90):
        zold = z
        offset = c + zold/sigma
        grad_target = max(1.e-9,tolerance/(20*sigma))
        def evaluate(y, which):
            resid = offset - project(y)
            prop = sigma*np.sign(resid)*np.maximum(abs(resid)-penalty,0.)
            obj = .5*(np.sum(h*y*y)+np.sum(prop*prop)/sigma)
            if which == 0: return obj
            return obj,prop,h*y-transpose(prop)
        for it in range(65):
            obj,z,g = evaluate(y,1)
            ng = norm(g)
            if ng < grad_target or perf_counter()-start > seconds:
                break
            active=z!=0
            diagonal=h+sigma*((u2.T@active)@v2)
            def matvec(vec):
                w=vec.reshape(y.shape)
                return (h*w+sigma*transpose(active*project(w))).ravel()
            size=y.size
            op=LinearOperator((size,size),matvec=matvec,dtype=float)
            pre=LinearOperator((size,size),matvec=lambda t:t/diagonal.ravel(),dtype=float)
            eta=max(.0001,min(.25,np.sqrt(ng)*.07))
            direction,info=cg(op,-g.ravel(),M=pre,rtol=eta,atol=grad_target*.1,maxiter=400)
            direction=direction.reshape(y.shape)
            dg=float(np.sum(g*direction))
            if info<0 or dg>=0 or not np.isfinite(dg):
                direction=-g/diagonal
                dg=float(np.sum(g*direction))
            step=1.
            for _ in range(27):
                trial=y+step*direction
                if evaluate(trial,0)<=obj+1.e-4*step*dg+1.e-13*max(1.,obj):
                    y=trial
                    break
                step*=.5
            else:
                break
        _,z,g=evaluate(y,1)
        grad=(s0@z)@s1-c
        active=z!=0.
        err=np.maximum(abs(grad)-penalty,0.)
        err[active]=abs(grad[active]+penalty*np.sign(z[active]))
        kkt=float(np.max(err))
        if observe: observe(outer,it,sigma,kkt,norm(g),np.count_nonzero(z),perf_counter()-start)
        if kkt<=tolerance:
            return z,dict(converged=True,iterations=outer+1,kkt_max=kkt,tolerance=tolerance,
                          objective=float(.5*np.sum(z*(grad-c))+penalty*np.sum(abs(z))),
                          solver="reduced_dual_augmented_lagrangian_full_KKT")
        if perf_counter()-start > seconds:
            break
        if kkt>previous*.4:
            sigma=min(2.5*sigma,4.e5)
        previous=kkt
    return None,dict(converged=False,kkt_max=kkt,tolerance=tolerance)
