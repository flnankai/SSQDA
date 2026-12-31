"""Failure-only numerical recovery for the archived QUADRO equality QP."""
from time import perf_counter
import warnings

import numpy as np
from scipy import linalg


class PackedObjective:
    """Frobenius-orthonormal coordinates on symmetric matrices plus the linear part."""

    def __init__(self, objective, lam1, lam2):
        self.objective = objective
        self.p = objective.p
        self.i, self.j = np.triu_indices(self.p)
        self.nq = len(self.i)
        self.w = np.sqrt(np.where(self.i==self.j,1.,2.))
        self.a = self.pack(objective.a)
        self.cost = np.r_[lam1*self.w, np.full(self.p,lam2)]
        self.weights = np.r_[self.w,np.ones(self.p)]

    def pack(self, x):
        mat = x[:self.p*self.p].reshape(self.p,self.p)
        return np.r_[mat[self.i,self.j]*self.w,x[self.p*self.p:]]

    def unpack(self, z):
        mat = np.zeros((self.p,self.p))
        mat[self.i,self.j] = mat[self.j,self.i] = z[:self.nq]/self.w
        return np.r_[mat.ravel(),z[self.nq:]]

    def hessian(self, ids):
        """Principal Hessian matching the archive's gradient on this face."""
        obj = self.objective
        qpos = np.flatnonzero(ids<self.nq)
        lpos = np.flatnonzero(ids>=self.nq)
        col = ids[qpos]
        i,j,w = self.i[col],self.j[col],self.w[col]
        h = np.zeros((len(ids),len(ids)))
        for weight,s,m in zip(obj.class_weights,obj.covariances,obj.means):
            # Columns of t implement Omega*m-delta in packed coordinates.
            t = np.zeros((self.p,len(ids)))
            t[i,qpos] = m[j]/w
            off = i!=j
            t[j[off],qpos[off]] = m[i[off]]/w[off]
            t[ids[lpos]-self.nq,lpos] = -1.
            h += (8.*weight)*(t.T@(s@t))
            base = s[np.ix_(i,i)]*s[np.ix_(j,j)]
            base += (s[np.ix_(i,j)]*s[np.ix_(j,i)])*off
            base *= w[:,None]/w[None,:]
            tr = s[i,j]*w
            h[np.ix_(qpos,qpos)] += weight*(4.*(1.+obj.gamma)*base
                                              +2.*obj.gamma*np.outer(tr,tr))
        return .5*(h+h.T)


def restricted_minimizer(packed, ids, signs):
    # Minimize on the signed active face, keeping the original a'x=1.
    # The diagonal scaling only changes the units of the linear solve.
    h = packed.hessian(ids)
    d = np.sqrt(np.maximum(np.diag(h),1e-28))
    a = packed.a[ids]/d
    scale = np.linalg.norm(a)
    if scale==0.: raise ArithmeticError('Active QUADRO moment row has zero norm')
    k = len(ids)
    mat = np.empty((k+1,k+1))
    mat[:k,:k] = (h/d[:,None])/d[None,:]
    mat[k,:k] = mat[:k,k] = a/scale
    mat[k,k] = 0.
    rhs = np.r_[-packed.cost[ids]*signs/d,1./scale]
    with warnings.catch_warnings():
        warnings.simplefilter('error',linalg.LinAlgWarning)
        try:
            sol = linalg.solve(mat,rhs,assume_a='sym',check_finite=False)
        except (linalg.LinAlgError,linalg.LinAlgWarning):
            sol = linalg.lstsq(mat,rhs,check_finite=False,lapack_driver='gelsy')[0]
    return sol[:k]/d,sol[-1]/scale


def polish(rank, obj, lam1, lam2, fitted, original, tol):
    start = perf_counter()
    packed = PackedObjective(obj,lam1,lam2)
    z = packed.pack(fitted)
    signs = np.sign(z)
    penalty = np.r_[np.full(obj.p**2,lam1),np.full(obj.p,lam2)]
    for it in range(1,2001):
        active = np.flatnonzero(signs)
        if not len(active): break
        old = z[active]
        opt,nu = restricted_minimizer(packed,active,signs[active])
        crossings = np.flatnonzero(opt*signs[active]<=0.)
        if len(crossings):
            # Take the first coefficient-to-zero step, retaining feasibility.
            den = old[crossings]-opt[crossings]
            steps = np.divide(old[crossings],den,out=np.zeros_like(den),where=den!=0)
            local = int(np.argmin(steps))
            z[active] = old+np.clip(steps[local],0.,1.)*(opt-old)
            hit = active[crossings[local]]
            z[hit] = signs[hit] = 0.
            continue
        z[active] = opt
        x = packed.unpack(z)
        grad = obj.gradient(x)
        stat = grad+nu*obj.a
        kkt = rank._kkt_l1(stat,x,penalty)
        equality = abs(float(obj.a@x)-1.)
        if kkt <= tol*(1.+max(lam1,lam2)) and equality <= 1e-9:
            diag = dict(original)
            diag.update(converged=True,iterations=original['iterations']+it,
                kkt_residual=float(kkt),equality_residual=equality,
                objective=float(.5*x@grad+penalty@np.abs(x)),
                seconds=original['seconds']+perf_counter()-start,
                quadratic_nonzeros=int(np.count_nonzero(x[:obj.p**2])),
                linear_nonzeros=int(np.count_nonzero(x[obj.p**2:])),
                recovery_engine='signed_face_equality_QP',recovery_pivots=it,
                original_kkt_residual=original['kkt_residual'],
                equality_multiplier=float(nu))
            return x,diag
        # Full-space reduced costs certify all excluded coordinates. If one
        # violates stationarity, add the largest original-coordinate violation.
        projected = packed.pack(stat)
        violations = (np.abs(projected)-packed.cost)/packed.weights
        violations[active] = -np.inf
        enter = int(np.argmax(violations))
        if violations[enter] <= tol*(1.+max(lam1,lam2)): break
        signs[enter] = -np.sign(projected[enter])
    raise ArithmeticError('QUADRO recovery did not certify the full equality QP')


def install(rank):
    """Use the archive's solver first and retain its original warm-start path."""
    if getattr(rank,'_t3_quadro_recovery_installed',False):
        return
    native = rank._quadro_solve
    previous = {}

    def solve(obj,lam1,lam2,initial=None,max_iter=12000,tol=2e-6):
        ratio = lam2/lam1
        pair = previous.pop(ratio,None)
        if pair is not None and initial is pair[0]:
            initial = pair[1]
        raw,diag = native(obj,lam1,lam2,initial=initial,max_iter=max_iter,tol=tol)
        if diag['converged']:
            return raw,diag
        better,checked = polish(rank,obj,lam1,lam2,raw,diag,tol)
        previous[ratio] = (better,raw)
        return better,checked

    rank._quadro_solve = solve
    rank._t3_quadro_recovery_installed = True
