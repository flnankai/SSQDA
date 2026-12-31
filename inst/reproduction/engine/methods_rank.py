"""Primary-paper reimplementations of CODA-LS, SSDA, and QUADRO.

No population parameters or validation/test data enter this module. See
rank_sources.json for the exact conventions and predeclared tuning grids.
The SSDA transformation/intercept were checked against TULIP 1.0.2 (GPL-2).
This module is distributed under GPL-2.0-only; see sources_rank/LICENSE_GPL-2.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
import numpy as np
from scipy import linalg, optimize, special, stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

METHODS = ["CODA-LS", "SSDA", "QUADRO"]
RANK_RATIOS = (1., .5, .2, .1, .05, .02, .01, .005)
QUADRO_LAMBDAS = (16., 4., 1., .25, .0625)
QUADRO_PENALTY_RATIOS = (2., .5)


def _soft(x, a):
    return np.sign(x) * np.maximum(np.abs(x) - a, 0.)


def _kkt_l1(gradient, beta, lam):
    active = beta != 0
    penalty = np.broadcast_to(lam, beta.shape)
    r = np.maximum(np.abs(gradient) - penalty, 0.)
    r[active] = np.abs(gradient[active] + penalty[active]*np.sign(beta[active]))
    return float(np.max(r, initial=0.))


def _ecdf_norm(sorted_x, new_x, tail):
    n, p = sorted_x.shape
    result = np.empty_like(new_x, dtype=float)
    for j in range(p):
        f = np.searchsorted(sorted_x[:, j], new_x[:, j], side="right") / n
        result[:, j] = special.ndtri(np.clip(f, tail, 1. - tail))
    return result


@dataclass
class RankTransform:
    sorted_groups: tuple
    weights: np.ndarray
    tails: tuple
    scale: np.ndarray
    offset: np.ndarray

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        z = sum(w * _ecdf_norm(s, X, tail)
                for w, s, tail in zip(self.weights, self.sorted_groups, self.tails))
        return z * self.scale + self.offset


@dataclass
class RankLinearModel:
    transform: RankTransform
    beta: np.ndarray
    intercept: float

    def decision_function(self, X):
        return self.transform.transform(X) @ self.beta + self.intercept

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(np.int8)


def _candidate_id(ratio):
    return "lambda_ratio_" + format(ratio, ".8g")


def _coda_path(X, y, selected_id, config):
    t0 = time.perf_counter()
    groups = [X[y == k] for k in (0, 1)]
    sizes = np.array([len(g) for g in groups])
    weights = sizes / sizes.sum()
    means = np.array([g.mean(axis=0) for g in groups])
    pooled = np.zeros((X.shape[1], X.shape[1]))
    negative_counts = []
    raw_variances = []
    for w, g in zip(weights, groups):
        ranks = stats.rankdata(g, axis=0, method="average")
        ranks -= ranks.mean(axis=0)
        norm = np.linalg.norm(ranks, axis=0)
        if np.any(norm == 0):
            raise ValueError("CODA undefined for a constant training coordinate")
        rho = (ranks.T @ ranks) / np.outer(norm, norm)
        R = 2 * np.sin(np.pi * np.clip(rho, -1, 1) / 6)
        np.fill_diagonal(R, 1.)
        eig, U = linalg.eigh(R, check_finite=False)
        negative_counts.append(int(np.count_nonzero(eig < 0)))
        # The spectral truncation option is explicitly stated in CODA Sec 3.3.
        R = (U * np.maximum(eig, 0.)) @ U.T
        variance = g.var(axis=0, ddof=0)
        raw_variances.append(variance)
        sd = np.sqrt(variance)
        pooled += w * (R * np.outer(sd, sd))
    md = means[1] - means[0]
    nu = float(np.prod(weights))
    H = pooled + nu * np.outer(md, md)
    b = nu * md
    eig, U = linalg.eigh(H, check_finite=False)
    if eig[0] < -1e-8 * max(1., eig[-1]):
        raise ValueError("CODA Hessian is indefinite after PSD projection")
    keep = eig > max(1e-14, eig[-1]*1e-13)
    # A.T A / m = H; A.T z / m = b. This is exactly Eq (13).
    m = int(np.count_nonzero(keep))
    A = np.asfortranarray(np.sqrt(m*eig[keep])[:, None] * U[:, keep].T)
    z = np.sqrt(m) * (U[:, keep].T @ b) / np.sqrt(eig[keep])
    b_projection_error = float(np.max(np.abs(A.T @ z / m - b)))
    transform = RankTransform(tuple(np.sort(g, axis=0) for g in groups), weights,
                              tuple(1/(2*len(g)) for g in groups),
                              1 / np.sqrt(np.diag(pooled)), weights @ means)
    mean = weights @ means
    alpha_max = float(np.max(np.abs(b)))
    estimator = Lasso(fit_intercept=False, warm_start=True, max_iter=30000,
                      tol=1e-10, selection="cyclic", precompute=True)
    out = []
    for ratio in RANK_RATIOS:
        cid = _candidate_id(ratio)
        lam = alpha_max * ratio
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.set_params(alpha=max(lam, 1e-20))
            estimator.fit(A, z)
        beta = estimator.coef_.copy()
        residual = _kkt_l1(H @ beta - b, beta, lam)
        valid = residual <= 1e-7 * (1 + np.max(np.abs(b)))
        if selected_id is None or cid == selected_id:
            out.append(dict(candidate_id=cid, status="ok" if valid else "solver_kkt_failed",
                model=RankLinearModel(transform, beta, -float(mean @ beta)) if valid else None,
                params=dict(lambda_ratio=ratio, lambda_value=lam, nu=nu,
                            psd_projection="negative_eigenvalue_truncation",
                            transform_scale="literal_published_inverse_sd"),
                diagnostics=dict(kkt_residual=residual, iterations=int(estimator.n_iter_),
                    dual_gap=float(estimator.dual_gap_), support=int(np.count_nonzero(beta)),
                    negative_rank_eigenvalues=negative_counts,
                    quadratic_factor_linear_error=b_projection_error,
                    convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in caught),
                    elapsed_seconds=time.perf_counter()-t0)))
        if cid == selected_id:
            break
    return out


def _ssda_path(X, y, selected_id, config):
    t0 = time.perf_counter()
    groups = [X[y == k] for k in (0, 1)]
    weights = np.array([len(g) for g in groups], dtype=float) / len(y)
    sorted_groups = tuple(np.sort(g, axis=0) for g in groups)
    tails = tuple(1/len(g)**2 for g in groups)
    # Class 0 is the reference distribution. Reversing the reference adds a
    # common shift, which is absorbed by the learned discriminant intercept.
    mu1_from0 = _ecdf_norm(sorted_groups[0], groups[1], tails[0]).mean(axis=0)
    mu1_from1 = -_ecdf_norm(sorted_groups[1], groups[0], tails[1]).mean(axis=0)
    mu1 = weights[0]*mu1_from0 + weights[1]*mu1_from1
    transform = RankTransform(sorted_groups, weights, tails, np.ones(X.shape[1]),
                              weights[1]*mu1)
    Z = transform.transform(X)
    Zc = np.asfortranarray(Z-Z.mean(axis=0))
    target = y.astype(float)
    yc = target-target.mean()
    alpha_max = float(np.max(np.abs(Zc.T @ yc/len(y))))
    means = np.array([Z[y == k].mean(axis=0) for k in (0, 1)])
    md = means[1]-means[0]
    Zwithin = Z-means[y]
    estimator = Lasso(fit_intercept=False, warm_start=True, max_iter=30000,
                      tol=1e-10, selection="cyclic", precompute=True)
    out=[]
    for ratio in RANK_RATIOS:
        cid = _candidate_id(ratio)
        lam = alpha_max * ratio
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.set_params(alpha=max(lam, 1e-20))
            estimator.fit(Zc, yc)
        beta = estimator.coef_.copy()
        residual = _kkt_l1(Zc.T @ (Zc@beta-yc)/len(y), beta, lam)
        valid = residual <= 1e-7*(1+alpha_max)
        separation=float(md @ beta)
        if separation < 0:
            beta *= -1
            separation *= -1
        intercept=-float((means[0]+means[1]) @ beta)/2
        if not np.any(beta):
            intercept=float(weights[1]-weights[0])
        elif weights[0] != weights[1]:
            if separation <= 1e-14:
                valid=False
            else:
                variance=float(np.sum((Zwithin@beta)**2)/(len(y)-2))
                intercept += np.log(weights[1]/weights[0])*variance/separation
        if selected_id is None or cid == selected_id:
            out.append(dict(candidate_id=cid,status="ok" if valid else "solver_kkt_failed",
                model=RankLinearModel(transform,beta,intercept) if valid else None,
                params=dict(lambda_ratio=ratio,lambda_value=lam,
                            standardize=False,transform="pooled_class_normal_scores"),
                diagnostics=dict(kkt_residual=residual,iterations=int(estimator.n_iter_),
                    dual_gap=float(estimator.dual_gap_),support=int(np.count_nonzero(beta)),
                    convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in caught),
                    elapsed_seconds=time.perf_counter()-t0)))
        if cid == selected_id:
            break
    return out


def _catoni_mean(X):
    """Fan et al. (2015), Sec 4.1: v=3 max sample variance, delta=(n v p)^-2."""
    n, p = X.shape
    log_delta_inverse = 2*np.log(max(n, p))
    if n <= 2*log_delta_inverse:
        raise ValueError("Catoni pilot requires n > 4 log(max(n,p))")
    v = 3 * float(np.max(np.var(X, axis=0, ddof=1)))
    if v <= 0:
        return X.mean(axis=0)
    alpha = np.sqrt(2*log_delta_inverse /
                    (n*(v+2*v*log_delta_inverse/(n-2*log_delta_inverse))))
    lo, hi = X.min(axis=0), X.max(axis=0)
    center = X.mean(axis=0)
    for iteration in range(100):
        u = alpha*(X-center)
        au = np.abs(u)
        denominator = 1+au+.5*u*u
        score = np.sum(np.sign(u)*np.log1p(au+.5*u*u), axis=0)
        if np.max(np.abs(score)) < 1e-10:
            break
        lo = np.where(score > 0, center, lo)
        hi = np.where(score < 0, center, hi)
        deriv = -alpha*np.sum((1+au)/denominator, axis=0)
        new = center-score/deriv
        center = np.where((new > lo)&(new < hi), new, (lo+hi)/2)
    return center


def _project_l1_ball(x, radius):
    if np.sum(np.abs(x)) <= radius:
        return x.copy()
    values = np.sort(np.abs(x).ravel())[::-1]
    cumulative = np.cumsum(values)
    index = np.flatnonzero(values > (cumulative-radius)/np.arange(1, len(values)+1))[-1]
    threshold = (cumulative[index]-radius)/(index+1)
    return _soft(x, threshold)


def _psd_maxnorm_projection(A, tol=2e-7, max_iter=6000):
    """Solve QUADRO Eq (11), min_{P>=0} ||P-A||_max, by consensus ADMM.

    The dual certificate is a PSD Z with entrywise l1 norm <=1, having
    lower bound -<Z,A>. This is not a replacement by spectral clipping.
    """
    initial_eig = linalg.eigvalsh(A, check_finite=False)
    if initial_eig[0] >= 0:
        return A.copy(), dict(iterations=0, initial_min_eigenvalue=float(initial_eig[0]),
                              primal_objective=0., dual_lower_bound=0., gap=0., residual=0.)
    scale = float(max(1., np.max(np.abs(A))))
    B = A/scale
    Y = B.copy()
    U = np.zeros_like(B)
    rho = 2.
    gap = residual = np.inf
    for it in range(1, max_iter+1):
        eig, V = linalg.eigh(Y-U, check_finite=False)
        P = (V*np.maximum(eig, 0.)) @ V.T
        R = P+U-B
        Yold = Y
        Y = B+R-_project_l1_ball(R, 1/rho)
        U += P-Y
        if it % 10 == 0:
            primal = float(np.max(np.abs(P-B)))
            # The equality multiplier rho*U is PSD at the optimum.
            eigz, Vz = linalg.eigh(rho*U, check_finite=False)
            Z = (Vz*np.maximum(eigz, 0.)) @ Vz.T
            Z /= max(1., float(np.sum(np.abs(Z))))
            dual = max(0., -float(np.sum(Z*B)))
            gap = max(0., primal-dual)
            residual = float(np.max(np.abs(P-Y)))
            if gap <= tol and residual <= tol:
                break
            # Residual balancing only changes the ADMM algorithm, not Eq (11).
            rp = np.linalg.norm(P-Y)
            rd = rho*np.linalg.norm(Y-Yold)
            if rp > 10*rd and rho < 1e5:
                rho *= 2
                U /= 2
            elif rd > 10*rp and rho > 1e-5:
                rho /= 2
                U *= 2
    else:
        raise RuntimeError("Max-norm PSD projection did not meet its primal-dual gap tolerance")
    P=(P+P.T)/2
    return scale*P, dict(iterations=it, initial_min_eigenvalue=float(initial_eig[0]),
                         primal_objective=scale*primal, dual_lower_bound=scale*dual,
                         gap=scale*gap, residual=scale*residual)


def _clime_precision(S, lam):
    p = len(S)
    A = np.block([[S,-S],[-S,S]])
    objective = np.ones(2*p)
    precision = np.empty((p,p))
    max_violation=0.
    total_iterations=0
    for j in range(p):
        target=np.zeros(p)
        target[j]=1.
        bounds=np.r_[target+lam, -target+lam]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optimize.OptimizeWarning)
            res=optimize.linprog(objective, A_ub=A, b_ub=bounds, bounds=(0,None),
                method="highs-ds", options={"threads":1,
                    "primal_feasibility_tolerance":1e-8,"dual_feasibility_tolerance":1e-8})
        if not res.success:
            raise RuntimeError("CLIME column LP failed: "+res.message)
        precision[:,j]=res.x[:p]-res.x[p:]
        max_violation=max(max_violation,float(np.max(np.abs(S@precision[:,j]-target))-lam))
        total_iterations+=int(res.nit)
    # Cai, Liu & Luo (2011), Eq (2): retain the entry of smaller magnitude.
    choose=np.abs(precision)<=np.abs(precision.T)
    precision=np.where(choose,precision,precision.T)
    precision=(precision+precision.T)/2
    if max_violation>2e-7:
        raise RuntimeError("CLIME primal feasibility check failed")
    return precision, dict(lambda_value=float(lam), max_column_constraint_violation=max_violation,
                           lp_iterations=total_iterations, columns=p)


def _quadro_pilots(X,y):
    n,p=X.shape
    means=[]
    covariances=[]
    gammas=[]
    diagnostics=[]
    weights=np.bincount(y)/n
    for k in (0,1):
        t0=time.perf_counter()
        group=X[y==k]
        nk=len(group)
        mean=_catoni_mean(group)
        second=_catoni_mean(group**2)
        variance=np.maximum(second-mean**2,1e-8)
        i,j=np.triu_indices(nk,1)
        differences=np.sign(group[i]-group[j])
        tau=differences.T@differences/len(i)
        correlation=np.sin(np.pi*tau/2)
        np.fill_diagonal(correlation,1.)
        covariance_raw=correlation*np.sqrt(np.outer(variance,variance))
        covariance,psd_diagnostics=_psd_maxnorm_projection(covariance_raw)
        pilot_elapsed=time.perf_counter()-t0
        t1=time.perf_counter()
        sample_covariance=np.cov(group,rowvar=False,ddof=0)
        precision,clime_diagnostics=_clime_precision(sample_covariance,np.sqrt(np.log(p)/nk))
        centered=group-mean
        mahalanobis=np.einsum("ij,jk,ik->i",centered,precision,centered,optimize=True)
        gamma=max(0.,float(np.mean(mahalanobis**2)/(p*(p+2))-1))
        means.append(mean)
        covariances.append(covariance)
        gammas.append(gamma)
        diagnostics.append(dict(class_label=k,psd_projection=psd_diagnostics,
            clime=clime_diagnostics,gamma=gamma,
            mean_covariance_seconds=pilot_elapsed,clime_seconds=time.perf_counter()-t1))
    gamma=float(weights@gammas)
    return means,covariances,gamma,weights,diagnostics


class _QuadroObjective:
    def __init__(self, means, covariances, gamma, weights):
        self.means=means
        self.covariances=covariances
        self.gamma=gamma
        self.p=len(means[0])
        self.kappa=float(weights[0]/weights[1])
        self.class_weights=(1.,self.kappa)
        A=covariances[0]-covariances[1]+np.outer(means[0],means[0])-np.outer(means[1],means[1])
        b=2*(means[1]-means[0])
        self.a=np.r_[A.ravel(),b]
        self.a2=float(self.a@self.a)
        if self.a2<=1e-20:
            raise ValueError("QUADRO moment-separation constraint is infeasible")
        self.L=0.
        for w,S,m in zip(self.class_weights,covariances,means):
            spectral=float(linalg.eigvalsh(S,check_finite=False)[-1])
            self.L+=w*(4*(1+gamma)*spectral**2+2*gamma*np.sum(S*S)
                        +8*spectral*(np.sum(m*m)+1))

    def gradient(self, x):
        p=self.p
        O=x[:p*p].reshape(p,p)
        delta=x[p*p:]
        gO=np.zeros_like(O)
        gd=np.zeros_like(delta)
        for w,S,m in zip(self.class_weights,self.covariances,self.means):
            v=O@m-delta
            Sv=S@v
            gO+=w*(4*(1+self.gamma)*(S@O@S)
                    +2*self.gamma*np.sum(O*S)*S
                    +4*(np.outer(Sv,m)+np.outer(m,Sv)))
            gd-=w*8*Sv
        gO=(gO+gO.T)/2
        return np.r_[gO.ravel(),gd]

    def moment_variance(self,x):
        p=self.p
        O=x[:p*p].reshape(p,p)
        delta=x[p*p:]
        M=[]
        V=[]
        for S,m in zip(self.covariances,self.means):
            tr=float(np.sum(O*S))
            v=O@m-delta
            M.append(tr+float(m@O@m-2*m@delta))
            V.append(2*(1+self.gamma)*float(np.trace(O@S@O@S))
                     +self.gamma*tr**2+4*float(v@S@v))
        return np.array(M),np.array(V)


def _prox_affine_l1(v, threshold, a, a2):
    """Exact prox of weighted l1 plus indicator{a'x=1}; scalar dual root."""
    middle=float((a@v-1)/a2)
    radius=float(np.abs(a)@threshold/a2)
    lo=middle-radius-1e-14
    hi=middle+radius+1e-14
    nu=middle
    for it in range(100):
        z=_soft(v-nu*a,threshold)
        value=float(a@z-1)
        if abs(value)<=2e-12:
            return z,nu
        if value>0:
            lo=nu
        else:
            hi=nu
        active=z!=0
        slope=float(a[active]@a[active])
        next_nu=nu+value/slope if slope>0 else np.nan
        nu=next_nu if lo<next_nu<hi else (lo+hi)/2
    raise RuntimeError("Constrained proximal scalar root did not converge")


def _quadro_solve(objective,lam1,lam2,initial=None,max_iter=12000,tol=2e-6):
    p=objective.p
    penalty=np.r_[np.full(p*p,lam1),np.full(p,lam2)]
    L=objective.L
    x=objective.a/objective.a2 if initial is None else initial.copy()
    y=x.copy()
    momentum=1.
    kkt=np.inf
    t0=time.perf_counter()
    for it in range(1,max_iter+1):
        gradient=objective.gradient(y)
        new,nu=_prox_affine_l1(y-gradient/L,penalty/L,objective.a,objective.a2)
        if it%10==0 or it==1:
            new_gradient=objective.gradient(new)
            r=new_gradient+L*nu*objective.a
            kkt=_kkt_l1(r,new,penalty)
            if kkt<=tol*(1+max(lam1,lam2)):
                x=new
                break
        next_momentum=(1+np.sqrt(1+4*momentum**2))/2
        acceleration=(momentum-1)/next_momentum
        if float((y-new)@(new-x))>0:
            next_momentum=1.
            acceleration=0.
        y=new+acceleration*(new-x)
        x=new
        momentum=next_momentum
    gradient=objective.gradient(x)
    constraint=float(abs(objective.a@x-1))
    value=float(.5*x@gradient+penalty@np.abs(x))
    converged=bool(kkt<=tol*(1+max(lam1,lam2)) and constraint<=1e-9)
    return x,dict(converged=converged,iterations=it,kkt_residual=float(kkt),
        kkt_tolerance=float(tol*(1+max(lam1,lam2))),equality_residual=constraint,
        objective=value,lipschitz_upper_bound=float(L),seconds=time.perf_counter()-t0,
        quadratic_nonzeros=int(np.count_nonzero(x[:p*p])),
        linear_nonzeros=int(np.count_nonzero(x[p*p:])))


def _quadro_threshold(means,variances,weights):
    """Globally minimize the Sec 6.2 Gaussian approximation over a threshold.

    Our equivalent sign convention is M0-M1=1 and predict1 when Q<c.
    Density intersections and both constant-class limits exhaust candidates.
    """
    if np.any(variances<=0):
        raise ValueError("QUADRO projection variance must be positive")
    v0,v1=variances
    m0,m1=means
    a=.5*(1/v1-1/v0)
    b=m0/v0-m1/v1
    c=np.log(weights[0]/weights[1])+.5*np.log(v1/v0)-.5*m0*m0/v0+.5*m1*m1/v1
    candidates=[-np.inf,np.inf]
    if abs(a)<1e-13*max(1.,abs(b),abs(c)):
        if abs(b)>1e-15:
            candidates.append(-c/b)
    else:
        discriminant=b*b-4*a*c
        if discriminant>=0:
            candidates.extend([(-b-np.sqrt(discriminant))/(2*a),
                               (-b+np.sqrt(discriminant))/(2*a)])
    risk=[weights[0]*special.ndtr((t-m0)/np.sqrt(v0))
          +weights[1]*special.ndtr((m1-t)/np.sqrt(v1)) for t in candidates]
    best=int(np.argmin(risk))
    return float(candidates[best]),float(risk[best])


@dataclass
class QuadroModel:
    omega: np.ndarray
    delta: np.ndarray
    threshold: float

    def decision_function(self,X):
        X=np.asarray(X,dtype=float)
        return np.einsum("ij,jk,ik->i",X,self.omega,X,optimize=True)-2*X@self.delta-self.threshold

    def predict(self,X):
        return (self.decision_function(X)<0).astype(np.int8)


def _quadro_candidate_id(lam1,ratio):
    return "lambda1_"+format(lam1,".8g")+"_r_"+format(ratio,".8g")


def _quadro_path(X,y,selected_id,config):
    t0=time.perf_counter()
    means,covariances,gamma,weights,pilot_diagnostics=_quadro_pilots(X,y)
    objective=_QuadroObjective(means,covariances,gamma,weights)
    warm={r:None for r in QUADRO_PENALTY_RATIOS}
    out=[]
    for lam1 in QUADRO_LAMBDAS:
        for ratio in QUADRO_PENALTY_RATIOS:
            cid=_quadro_candidate_id(lam1,ratio)
            # Computing the fixed warm path is permitted for a selected refit.
            coef,diag=_quadro_solve(objective,lam1,ratio*lam1,initial=warm[ratio])
            warm[ratio]=coef
            if selected_id is not None and cid!=selected_id:
                continue
            model=None
            status="solver_kkt_failed"
            if diag["converged"]:
                M,V=objective.moment_variance(coef)
                threshold,approx_risk=_quadro_threshold(M,V,weights)
                p=X.shape[1]
                model=QuadroModel(coef[:p*p].reshape(p,p).copy(),coef[p*p:].copy(),threshold)
                status="ok"
                diag.update(projected_means=M.tolist(),projected_variances=V.tolist(),
                            threshold=threshold,normal_approximation_risk=approx_risk)
            diag.update(gamma=gamma,pilots=pilot_diagnostics,total_seconds=time.perf_counter()-t0)
            out.append(dict(candidate_id=cid,status=status,model=model,
                params=dict(lambda1=lam1,lambda2=ratio*lam1,penalty_ratio=ratio,
                            gamma_estimator="Catoni_CLIME_radial_fourth_moment",
                            pilot="Catoni_marginals_Kendall_maxnorm_PSD"),diagnostics=diag))
            if cid==selected_id:
                return out
    return out


def fit_path(X, y, method, seed, config=None, selected_id=None):
    """Fit training-only candidates, or refit a selected candidate on new training data."""
    X=np.asarray(X,dtype=float)
    y=np.asarray(y,dtype=int)
    config={} if config is None else config
    if X.ndim!=2 or y.shape!=(len(X),) or set(np.unique(y))!={0,1}:
        raise ValueError("Expected finite n by p data and labels 0/1")
    if not np.all(np.isfinite(X)) or min(np.bincount(y))<3:
        raise ValueError("Nonfinite data or insufficient class samples")
    if method=="CODA-LS":
        out=_coda_path(X,y,selected_id,config)
    elif method=="SSDA":
        out=_ssda_path(X,y,selected_id,config)
    elif method=="QUADRO":
        out=_quadro_path(X,y,selected_id,config)
    else:
        raise ValueError("Unknown rank method: "+str(method))
    if not out:
        raise ValueError("Unknown candidate_id: "+str(selected_id))
    return out
