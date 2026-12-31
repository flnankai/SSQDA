"""Classical, machine-learning and robust plug-in classifiers.

The original manuscript did not specify the five ML architectures/grids. Those
choices are declared here, rather than described as recovered original code.
S scatter is the biweight S objective with normal consistency and b=0.25,
computed by multistart reweighting; it is not a generic Huber M estimator.
"""
from __future__ import annotations
import hashlib
import warnings
from functools import lru_cache
import numpy as np
from scipy import linalg, optimize, stats
from sklearn.covariance import MinCovDet
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

METHODS = ['Ridge-LDA', 'Ridge-QDA', 'Random-Forest', 'Neural-Net',
           'SVM-RBF', 'Logistic', 'KNN', 'MCD-LDA', 'MCD-QDA', 'S-LDA', 'S-QDA']
FIXED_METHODS = {'MCD-LDA', 'MCD-QDA', 'S-LDA', 'S-QDA'}
_CACHE = {}


def clear_cache():
    _CACHE.clear()


def _fingerprint(X, y, seed):
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(X).view(np.uint8))
    h.update(np.ascontiguousarray(y).view(np.uint8))
    return (h.hexdigest(), int(seed))


class GaussianPlugin:
    def __init__(self, centers, covariances, priors):
        self.centers = centers
        self.precisions = []
        self.constants = []
        for S, prior in zip(covariances, priors):
            chol = linalg.cho_factor(S, lower=True, check_finite=False)
            self.precisions.append(linalg.cho_solve(chol, np.eye(len(S)), check_finite=False))
            self.constants.append(2*np.log(np.diag(chol[0])).sum()-2*np.log(prior))

    def predict(self, X):
        costs = []
        for m, P, c in zip(self.centers, self.precisions, self.constants):
            Z = X-m
            costs.append(np.einsum('ij,ij->i', Z@P, Z)+c)
        return (costs[1] < costs[0]).astype(np.int8)


@lru_cache(maxsize=32)
def s_cutoff(p, b):
    """E rho(||N_p||/c)=b, normalized Tukey biweight rho in [0,1]."""
    def expectation(c):
        t = c*c
        return (3*p*stats.chi2.cdf(t,p+2)/t
                -3*p*(p+2)*stats.chi2.cdf(t,p+4)/(t*t)
                +p*(p+2)*(p+4)*stats.chi2.cdf(t,p+6)/(t*t*t)
                +stats.chi2.sf(t,p))
    return optimize.brentq(lambda c: expectation(c)-b, np.sqrt(p)*.05,
                           np.sqrt(p)*100, xtol=1e-11)


def _rho(u):
    t = np.minimum(np.maximum(u,0.)**2,1.)
    return t*(3-3*t+t*t)


def _dist(X, m, shape):
    C = linalg.cho_factor(shape, lower=True, check_finite=False)
    Z = X-m
    return np.sqrt(np.maximum(np.einsum('ij,ij->i',
        Z, linalg.cho_solve(C,Z.T,check_finite=False).T),0.))


def _normalize(S):
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0:
        raise np.linalg.LinAlgError('Nonpositive scatter determinant')
    return S*np.exp(-logdet/len(S))


def _scale(d, c, b):
    upper = max(float(np.max(d))/c, 1e-12)
    return optimize.brentq(lambda s: float(np.mean(_rho(d/(s*c))))-b,
                           upper*1e-10, upper*100, xtol=1e-11)


def _s_refine(X, m, shape, c, b, steps, tol=2e-6):
    d = _dist(X,m,shape)
    scale = _scale(d,c,b)
    converged = False
    delta = np.inf
    for it in range(steps):
        w = np.maximum(1-(d/(scale*c))**2,0.)**2
        if np.count_nonzero(w) <= X.shape[1]:
            raise np.linalg.LinAlgError('Insufficient nonzero S weights')
        m_new = np.einsum('i,ij->j',w,X)/w.sum()
        Z = X-m_new
        shape_new = _normalize((Z*w[:,None]).T@Z)
        d_new = _dist(X,m_new,shape_new)
        scale_new = _scale(d_new,c,b)
        S = scale*scale*shape
        S_new = scale_new*scale_new*shape_new
        delta = max(float(np.linalg.norm(m_new-m)/(1+np.linalg.norm(m))),
                    float(np.linalg.norm(S_new-S,'fro')/(1+np.linalg.norm(S,'fro'))))
        m, shape, d, scale = m_new, shape_new, d_new, scale_new
        if delta <= tol:
            converged=True
            break
    return dict(center=m,shape=shape,scale=scale,cov=scale*scale*shape,
                iterations=it+1,converged=converged,relative_change=delta,
                rho_equation_residual=float(abs(np.mean(_rho(d/(scale*c)))-b)))


def s_scatter(X, seed, b=.25, starts=20, best=5):
    """Biweight S scatter, multi-start search of the S scale objective.

    Default b=.25 is fixed before experiments. At n=200,p=100 it avoids
    the degeneracy of naively requesting b=.5 in this dimensional regime.
    No inverse or diagonal is replaced by its population counterpart.
    """
    n,p=X.shape
    if n <= p+1 or b >= 1-p/n:
        raise ValueError('S objective degenerates at this n,p,b')
    c=s_cutoff(p,b)
    rng=np.random.default_rng(seed)
    initial=[]
    # Standard elemental p+1 starts, plus the full covariance start.
    for j in range(starts+1):
        Z=X if j==0 else X[rng.choice(n,p+1,replace=False)]
        m=Z.mean(axis=0)
        W=Z-m
        try:
            shape=_normalize(W.T@W/len(Z))
            state=_s_refine(X,m,shape,c,b,steps=2)
            initial.append(state)
        except (ValueError,np.linalg.LinAlgError):
            continue
    if not initial:
        raise RuntimeError('All S starts singular')
    candidates=[]
    for state in sorted(initial,key=lambda z:z['scale'])[:best]:
        try:
            out=_s_refine(X,state['center'],state['shape'],c,b,steps=300)
            if not out['converged']:
                out=_s_refine(X,out['center'],out['shape'],c,b,steps=1000)
            candidates.append(out)
        except (ValueError,np.linalg.LinAlgError):
            continue
    converged=[a for a in candidates if a['converged']]
    if not converged:
        raise RuntimeError('No converged S start')
    selected=min(converged,key=lambda z:z['scale'])
    diag={k:v for k,v in selected.items() if k not in {'center','shape','cov'}}
    diag.update(b=b,cutoff=c,starts_requested=starts+1,
                starts_valid=len(initial),refined=len(candidates),
                converged_starts=len(converged),global_optimum_claimed=False)
    return selected['center'],selected['cov'],diag


def _moments(X,y,seed,family):
    key=(_fingerprint(X,y,seed),family)
    if key in _CACHE:
        return _CACHE[key]
    centers=[];covs=[];diags=[];counts=[]
    for k in [0,1]:
        Z=X[y==k]; n,p=Z.shape;counts.append(n)
        if family=='ordinary':
            m=Z.mean(axis=0); W=Z-m
            S=W.T@W/(n-1);diag={}
        elif family=='mcd':
            if n<=p+1:
                raise ValueError('Classical MCD scatter undefined for n<=p+1')
            with warnings.catch_warnings(record=True) as ww:
                obj=MinCovDet(random_state=(seed+7919*k)%(2**32-1)).fit(Z)
            m,S=obj.location_,obj.covariance_
            diag=dict(raw_support=int(obj.raw_support_.sum()),
                reweighted_support=int(obj.support_.sum()),
                min_eigenvalue=float(linalg.eigvalsh(S,subset_by_index=[0,0])[0]),
                warnings=[str(w.message) for w in ww])
        else:
            m,S,diag=s_scatter(Z,(seed+7919*k)%(2**32-1))
        centers.append(m);covs.append(S);diags.append(diag)
    ans=(centers,covs,np.asarray(counts),diags)
    if len(_CACHE)>12:
        _CACHE.clear()
    _CACHE[key]=ans
    return ans


def candidates(method):
    if method.startswith('Ridge-'):
        return [(f'ridge_{a:g}',dict(ridge_multiplier=a)) for a in [100.,30.,10.,3.,1.,.3,.1,0.]]
    if method in FIXED_METHODS:
        return [('fixed',dict(scatter='reweighted_MCD' if method.startswith('MCD') else 'biweight_S',
                b=None if method.startswith('MCD') else .25,
                pooling='classwise_A' if method.endswith('LDA') else 'none'))]
    if method=='Random-Forest':
        return [(f'rf_m{m}_l{leaf}',dict(max_features=m,min_samples_leaf=leaf,n_estimators=300))
                for leaf in [5,1] for m in ['sqrt',.3,1.]]
    if method=='Neural-Net':
        return [(f'mlp_h{h}_a{a:g}',dict(hidden=h,alpha=a)) for h in [32,64] for a in [.01,.0001]]
    if method=='SVM-RBF':
        return [(f'svm_C{c:g}_g{g:g}',dict(C=c,gamma_multiplier=g))
                for c in [.1,1.,10.,100.,1000.,10000.] for g in [.1,1.,10.]]
    if method=='Logistic':
        return [(f'logit_C{c:g}',dict(C=c)) for c in [.001,.01,.1,1.,10.,100.]]
    if method=='KNN':
        return [(f'knn_{k}',dict(n_neighbors=k)) for k in [31,15,7,3,1]]
    raise KeyError(method)


def fit_path(X,y,method,seed,config=None,selected_id=None):
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=int)
    out=[]
    specs=candidates(method)
    if selected_id is not None:
        specs=[v for v in specs if v[0]==selected_id]
        if not specs:raise KeyError(selected_id)
    for cid,params in specs:
        diag={}; model=None;status='ok'
        try:
            with warnings.catch_warnings(record=True) as ww:
                if method.startswith(('Ridge-','MCD-','S-')):
                    family='ordinary' if method.startswith('Ridge') else ('mcd' if method.startswith('MCD') else 's')
                    mus,covs,counts,ds=_moments(X,y,seed,family)
                    diag['scatter']=ds
                    if method.endswith('LDA'):
                        S=sum(n*s for n,s in zip(counts,covs))/counts.sum()
                        covs=[S,S]
                    if family=='ordinary':
                        lam=params['ridge_multiplier']*np.sqrt(np.log(X.shape[1])/len(X))
                        covs=[s+lam*np.eye(X.shape[1]) for s in covs]
                        diag['ridge_lambda']=float(lam)
                    model=GaussianPlugin(mus,covs,counts/counts.sum())
                elif method=='Random-Forest':
                    model=RandomForestClassifier(**params,random_state=seed,n_jobs=1).fit(X,y)
                elif method=='Neural-Net':
                    estimator=MLPClassifier(hidden_layer_sizes=(params['hidden'],),alpha=params['alpha'],
                        solver='adam',max_iter=500,early_stopping=True,validation_fraction=.15,
                        n_iter_no_change=25,random_state=seed,tol=1e-4)
                    model=make_pipeline(StandardScaler(),estimator).fit(X,y)
                    diag.update(iterations=int(estimator.n_iter_),loss=float(estimator.loss_),
                                internal_validation_fraction=.15,hit_iteration_limit=bool(estimator.n_iter_>=500))
                elif method=='SVM-RBF':
                    model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=params['C'],
                        gamma=params['gamma_multiplier']/X.shape[1],tol=1e-4,cache_size=256)).fit(X,y)
                    diag['support_vectors']=int(model[-1].support_.size)
                elif method=='Logistic':
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=params['C'],
                        solver='lbfgs',max_iter=2000,tol=1e-6)).fit(X,y)
                    diag['iterations']=int(model[-1].n_iter_[0])
                elif method=='KNN':
                    model=make_pipeline(StandardScaler(),KNeighborsClassifier(
                        n_neighbors=params['n_neighbors'],weights='uniform',n_jobs=1)).fit(X,y)
                else:
                    raise KeyError(method)
                diag['warnings']=[str(w.message) for w in ww]
        except Exception as exc:
            status=type(exc).__name__+': '+str(exc)
        out.append(dict(candidate_id=cid,params=params,status=status,model=model,diagnostics=diag))
    return out
