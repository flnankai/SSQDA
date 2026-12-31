"""Active-set DA-QDA solvers.

The D loss has Hessian S1 (Kronecker) S0 under column vectorization.
Thus the Hessian on coordinates (i,j), (k,l) is S0[i,k]*S1[j,l].
Every accepted coefficient vector passes the archived all-coordinate KKT
test. No sparsity restriction on the returned solution is imposed.
"""
import numpy as np
from scipy import linalg, optimize, sparse
import warnings


class NullDirections:
    """Certify descent along null directions of a class's centered pixel rows."""
    def __init__(self, rows):
        self.p=rows.shape[1]
        rows=np.unique(rows,axis=0)
        self.F=rows[:-1]-rows[-1]
        left, singular, right=linalg.svd(self.F,full_matrices=False,check_finite=False)
        self.rank_ok=bool(len(singular)==len(self.F) and len(singular)>0
                          and singular[-1] > 1e-12*singular[0])
        self.basis=right.T
        if not self.rank_ok:
            return
        right_inverse=(right.T/singular)@left.T
        eps=np.finfo(float).eps
        n,p=self.F.shape
        # With F formed from pixel intensities in [0,1], each subtraction
        # incurs absolute error at most 2 eps. Bound the right inverse of
        # the exact difference matrix using the residual I-FR.
        # Allow for an extra centering subtraction for the stacked linear fit.
        self.f_error=8*eps*n
        rnorm=np.linalg.norm(right_inverse,1)*(1+4*p*eps)
        fnorm=np.linalg.norm(self.F,1)*(1+4*p*eps)
        defect=(np.linalg.norm(np.eye(n)-self.F@right_inverse,1)
                +8*p*eps*(1+fnorm*rnorm)+self.f_error*rnorm)
        self.rank_ok=defect<.5
        self.rnorm=rnorm/(1-defect) if self.rank_ok else np.inf
        self.fnorm=fnorm

    def lower_bound(self, vec, target):
        """Bound |c'u|/||u||_1 for an exact Fu=0 near the proposed vector."""
        if not self.rank_ok:
            return 0.
        eps=np.finfo(float).eps
        norm=np.linalg.norm(vec,1)*(1+4*self.p*eps)
        if not norm:
            return 0.
        error=(np.linalg.norm(self.F@vec,1)+4*self.p*eps*self.fnorm*norm+
               self.f_error*norm)
        change=self.rnorm*error
        scale=np.max(abs(target))
        # Target is a difference of two class MLE covariance columns.
        # Both input classes have normalized pixel intensities in [0,1].
        target_error=512*np.finfo(float).eps*self.p
        numerator=abs(vec@target)-4*self.p*eps*norm*scale-change*scale
        return max(0.,numerator/(norm+change)-target_error)

    def find_bound(self, columns, requested, budget=3):
        """Use cheap null projections, then columnwise Chebyshev LP duals."""
        if not self.rank_ok:
            return 0.,None
        residual=columns-self.basis@(self.basis.T@columns)
        rough=np.abs(np.sum(columns*residual,axis=0))/np.maximum(
            np.sum(np.abs(residual),axis=0),np.finfo(float).tiny)
        j=int(np.argmax(rough))
        best=self.lower_bound(residual[:,j],columns[:,j])
        witness=j
        if best>=requested:
            return best,witness
        design=np.c_[self.basis,-np.ones(self.p)]
        inequalities=np.vstack((design,np.c_[-self.basis,-np.ones(self.p)]))
        cost=np.r_[np.zeros(self.basis.shape[1]),1.]
        for j in np.argsort(np.max(np.abs(residual),axis=0))[-budget:][::-1]:
            col=columns[:,j]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optimize.OptimizeWarning)
                lp=optimize.linprog(cost,A_ub=inequalities,b_ub=np.r_[col,-col],
                    bounds=[(None,None)]*len(cost),method="highs-ds",
                    options={"threads":1})
            if lp.success:
                weights=lp.ineqlin.marginals
                direction=weights[:self.p]-weights[self.p:]
                lower=self.lower_bound(direction,col)
                if lower>best:
                    best,witness=lower,int(j)
                if best>requested:
                    break
        return best,witness


def _restricted_solve(H, rhs, initial, penalty, tolerance):
    """Minimize the smooth quadratic in a fixed orthant, with zero allowed."""
    diag = np.sqrt(np.diag(H))
    h=H
    h/=diag[:,None]
    h/=diag
    b = (rhs - penalty) / diag
    # A block principal-pivot step solves the nonnegative quadratic on an
    # estimated positive set. A solution satisfying both complementary
    # inequalities is also the global minimizer on this orthant.
    if len(b)<=4200:
        free=(initial>0) | (h@(initial*diag)-b < -tolerance/diag)
        best=len(b)+1
        for _ in range(13):
            active=np.flatnonzero(free)
            values=np.zeros_like(b)
            if len(active):
                try:
                    sub=h[np.ix_(active,active)]
                    chol=linalg.cho_factor(sub,overwrite_a=True,check_finite=False)
                    values[active]=linalg.cho_solve(chol,b[active],check_finite=False)
                except linalg.LinAlgError:
                    break
            bad_negative=free & (values<0.)
            gradient=h@values-b
            bad_inactive=(~free)&(gradient < -tolerance/(4*diag))
            bad=bad_negative|bad_inactive
            cnt=np.count_nonzero(bad)
            if not cnt:
                return values/diag
            if cnt>=best+12:
                break
            best=min(best,cnt)
            free^=bad
    def value(v):
        hv = h @ v
        return .5 * (v @ hv) - b @ v, hv - b
    solver = optimize.minimize(value, initial * diag, jac=True, method="L-BFGS-B",
                              bounds=[(0., None)]*len(b),
                              options={"ftol": 1e-15, "gtol": tolerance/(8*diag.max()),
                                       "maxiter": 55, "maxcor": 8})
    coeff=solver.x
    for _ in range(3):
        gradient=h@coeff-b
        active=np.flatnonzero((coeff>0)|(gradient < -tolerance/diag))
        if not (0<len(active)<5000):
            break
        subset=h[np.ix_(active,active)]
        try:
            chol=linalg.cho_factor(subset,check_finite=False,overwrite_a=True)
            solution=linalg.cho_solve(chol,b[active],check_finite=False)
        except linalg.LinAlgError:
            break
        trial=np.zeros_like(coeff)
        trial[active]=np.maximum(solution,0.)
        if np.min(solution)>=0:
            coeff=trial
            break
        direction=trial-coeff
        curvature=direction@(h@direction)
        descent=-gradient@direction
        if descent<=0 or curvature<=0:
            break
        coeff+=min(1.,descent/curvature)*direction
        coeff=np.maximum(coeff,0.)
    return coeff/diag


def _active_path_step(rhs, quadratic, gram, initial, penalty, tol, maxiter):
    shape = rhs.shape
    c = rhs.ravel()
    tol *= max(1., penalty, np.max(np.abs(c)))
    coef = initial.ravel().copy()
    if penalty >= np.max(np.abs(c)):
        coef.fill(0)
    for iteration in range(1, min(int(maxiter), 2001) + 1):
        idx = np.flatnonzero(coef)
        grad = quadratic(idx, coef[idx]).ravel() - c
        violation = np.maximum(abs(grad) - penalty, 0)
        violation[idx] = abs(grad[idx] + penalty*np.sign(coef[idx]))
        kkt = float(violation.max())
        if kkt <= tol:
            obj = .5 * coef[idx] @ (grad[idx]-c[idx]) + penalty*np.sum(abs(coef[idx]))
            return coef.reshape(shape), dict(converged=True, iterations=iteration-1,
                kkt_max=kkt, tolerance=tol, objective=float(obj), solver="active_full_kkt")
        violation[idx] = 0
        candidates = np.flatnonzero(violation > tol / 2)
        count = min(max(len(idx)//2, 16), 384)
        if len(candidates) > count:
            candidates = candidates[np.argpartition(violation[candidates], -count)[-count:]]
        work = np.r_[idx, candidates]
        if len(work) > 5000:
            return None, dict(converged=False, iterations=iteration, kkt_max=kkt,
                              reason="large_dense_working_set")
        signs = np.r_[np.sign(coef[idx]), -np.sign(grad[candidates])]
        h = gram(work)
        h *= signs[:, None]
        h *= signs
        mag = _restricted_solve(h, c[work]*signs, abs(coef[work]), penalty, tol)
        coef.fill(0.)
        coef[work] = signs*mag
    return None, dict(converged=False, iterations=iteration, kkt_max=kkt,
                      reason="iteration_limit_without_kkt_convergence")


class ActiveDTrace:
    def __init__(self, S0, S1, tol=1.e-5, maxiter=3000, groups=None):
        self.S0,self.S1=S0,S1
        self.C=S0-S1
        self.tol,self.maxiter=tol,maxiter
        self.initial=np.zeros_like(S0)
        self.groups=groups
        self.bound=None
        self.factors=[]
        for s in (S0,S1):
            val,vec=linalg.eigh(s, check_finite=False)
            positive=val > len(s)*np.finfo(float).eps*val[-1]
            self.factors.append(np.ascontiguousarray(vec[:,positive]*np.sqrt(val[positive])))

    def solve(self, penalty):
        p=len(self.C)
        if self.groups is not None and self.bound is None and penalty < .22*np.max(abs(self.C)):
            sources=[(self.C,self.groups[0]),(self.C.T,self.groups[1])]
            self.bound=0.
            self.witness=None
            for axis,(columns,raw) in enumerate(sources):
                basis=NullDirections(raw)
                lower,j=basis.find_bound(columns,.2*np.max(abs(self.C)))
                if lower>self.bound:
                    self.bound,self.witness=lower,(axis,j)
        if self.bound is not None and self.bound>penalty:
            return None,dict(converged=False,reason="certified_unbounded",
                             recession_ratio_lower_bound=self.bound,
                             axis=self.witness[0],coordinate=self.witness[1])
        def gram(idx):
            i,j=np.divmod(idx,p)
            return self.S0[np.ix_(i,i)]*self.S1[np.ix_(j,j)]
        def quadratic(idx, beta):
            if not len(idx):
                return np.zeros_like(self.C)
            i,j=np.divmod(idx,p)
            if len(idx) < 80:
                return (self.S0[:,i]*beta) @ self.S1[j,:]
            f,g=self.factors
            matrix=sparse.csr_matrix((beta,(i,j)),shape=(p,p))
            return (f@(f.T@(matrix@g)))@g.T
        result,diag=_active_path_step(self.C,quadratic,gram,self.initial,penalty,
                                      self.tol,self.maxiter)
        if result is not None:
            # Check against the full input covariances (including their numerical
            # null spaces), independently of the thin-factor working gradients.
            grad=self.S0@result@self.S1-self.C
            active=result!=0
            kkt=np.maximum(abs(grad)-penalty,0.)
            kkt[active]=abs(grad[active]+penalty*np.sign(result[active]))
            diag["kkt_max"]=float(kkt.max())
            if diag["kkt_max"]>diag["tolerance"]:
                return None,dict(diag,converged=False,reason="full_matrix_kkt")
            self.initial=result
        return result,diag


def solve_linear(S,gamma,penalty,initial=None,tol=1.e-6,maxiter=10000):
    def quadratic(idx,beta):
        return S[:,idx] @ beta if len(idx) else np.zeros_like(gamma)
    def gram(idx):
        return S[np.ix_(idx,idx)]
    return _active_path_step(gamma,quadratic,gram,
             np.zeros_like(gamma) if initial is None else initial,penalty,tol,maxiter)


def install(module):
    if getattr(module,"_pixel_da_installed",False):
        return
    baseline_path=module._fit_da_path
    def fit_da(X, y, config, selected_id):
        groups=(X[y==0],X[y==1])
        module.DTraceADMM=lambda *args,**kwargs: ActiveDTrace(*args,groups=groups,**kwargs)
        # For u annihilated by both class scatters, u'gamma=4u'(mu0-mu1)
        # independently of D. A single certificate covers the whole linear grid.
        bound=[None]
        def linear(S,gamma,penalty,**kwargs):
            if bound[0] is None and penalty<.17*np.max(abs(gamma)):
                stacked=np.vstack([g[:-1]-g[-1] for g in groups]+[np.zeros((1,X.shape[1]))])
                basis=NullDirections(stacked)
                rhs=4*(groups[0].mean(0)-groups[1].mean(0))
                bound[0],_=basis.find_bound(rhs[:,None],penalty,budget=1)
            if bound[0] is not None and penalty<bound[0]:
                return None,dict(converged=False,reason="certified_unbounded",
                                 recession_ratio_lower_bound=float(bound[0]))
            return solve_linear(S,gamma,penalty,**kwargs)
        module.solve_quadratic_lasso=linear
        try:
            result=baseline_path(X,y,config,selected_id)
            for rec in result:
                if rec["status"]=="ok":
                    continue
                diagnostics=rec["diagnostics"]
                reason=diagnostics.get("linear_solver",diagnostics["d_solver"]).get("reason")
                if reason=="certified_unbounded":
                    rec["status"]="objective_unbounded"
                else:
                    raise ArithmeticError((rec["candidate_id"],rec["status"],diagnostics))
            return result
        finally:
            module.DTraceADMM=ActiveDTrace
            module.solve_quadratic_lasso=solve_linear
    module._fit_da_path=fit_da
    module._pixel_da_installed=True
    module.DTraceADMM=ActiveDTrace
    module.solve_quadratic_lasso=solve_linear
