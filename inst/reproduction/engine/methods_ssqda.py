"""Training-only implementations of six constrained discriminant procedures.

API and labels follow METHOD_API.txt.  No population parameter, support or test
data enters fitting.  Candidate ids are fixed across folds.  The D program is
the manuscript's original constrained entrywise-l1 program, with full primal
and dual checks.  Failed candidates remain explicit failures.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
from scipy.stats import t as student_t

from solver import (solve_d_column_generation,solve_d_certified,solve_beta_lp,
                    d_operator,SolveResult)

METHODS = ["SSQDA-Huber", "SDAR", "SLDA", "SM--OCov", "OM--SSCov",
           "SSQDA-original-trace"]
DEFAULT_D_RATIOS = (1., .8, .6, .4, .2, .1, .05)
DEFAULT_BETA_RATIOS = (1., .8, .6, .4, .2, .1)
_OK_D = {"zero_optimum", "certified_column_generation", "certified_active_face",
         "certified_active_face_simplex","certified_primal_dual", "certified_rescaling"}
_OK_BETA = {"zero_optimum", "optimal_lp"}
_T5_MAD = float(np.sqrt(3./5.) * student_t.ppf(.75, 5))
_CACHE: OrderedDict = OrderedDict()
IMPLEMENTATION_VERSION = '20261108-certified-v2'
_SOURCE_HASHES = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                  for name in ('methods_ssqda.py','solver.py','dantzig_face_simplex.py')}


def _settings(config):
    raw = {} if config is None else dict(config)
    raw.update(raw.get("ssqda", {}))
    default = dict(
        rho_D=DEFAULT_D_RATIOS, rho_beta=DEFAULT_BETA_RATIOS,
        huber_delta=2., huber_a1_multiplier=1., huber_a2_multiplier=1.,
        spatial_median_tol=1e-9, spatial_median_maxiter=1000,
        solver_tolerance=1e-6, solver_time_limit=30., solver_retry_time_limit=30.,
        solver_max_columns=5050, solver_max_rounds=120, solver_batch_size=96,
        solver_max_matrix_entries=12000000, cache_datasets=2,
        solver_pdhg_iterations=(5000,20000,50000,100000),solver_pdhg_balance=.1,
        solver_face_max_trials=16,solver_face_max_basis=3000,
        determinant_floor=1e-8, decision_cutoff=1e-6,
        slda_covariance="pooled", coefficient_rounding=0.)
    default.update({key:raw[key] for key in default if key in raw})
    for key in ["rho_D", "rho_beta"]:
        values = tuple(float(v) for v in default[key])
        if not values or values[0] != 1. or any(v<=0 or v>1 for v in values):
            raise ValueError(key+" must start at 1 and lie in (0,1]")
        if tuple(sorted(set(values), reverse=True)) != values:
            raise ValueError(key+" must be distinct and decreasing")
        default[key] = values
    if not 0 < float(default['huber_delta']) <= 2:
        raise ValueError('huber_delta must lie in (0,2]')
    if default['huber_a1_multiplier']<=0 or default['huber_a2_multiplier']<=0:
        raise ValueError('Huber multipliers must be positive')
    if default['slda_covariance'] not in ('pooled','class2'):
        raise ValueError('slda_covariance must be pooled or class2')
    return default


def _array_key(*arrays):
    digest = hashlib.blake2b(digest_size=20)
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str(a.shape).encode())
        digest.update(a.dtype.str.encode())
        digest.update(a.view(np.uint8))
    return digest.hexdigest()


def clear_caches():
    """Release dataset, matrix-path and prediction caches between replications."""
    _CACHE.clear()


clear_cache = clear_caches


def cache_info():
    return {"datasets":len(_CACHE),
            "D_fits":sum(len(v['D']) for v in _CACHE.values()),
            "beta_fits":sum(len(v['beta']) for v in _CACHE.values())}


def huber_location(values, threshold, *, iterations=64):
    """Columnwise H_a, including the exact midpoint convention for flat roots.

    For even sample size a flat zero interval exists exactly when the gap
    between the middle order statistics is at least 2a. Its midpoint is the
    midpoint of those order statistics. All other roots are unique.
    """
    z = np.asarray(values, dtype=float)
    vector = z.ndim==1
    if vector:
        z = z[:,None]
    if z.ndim!=2 or len(z)==0 or not np.all(np.isfinite(z)):
        raise ValueError('Huber observations must be a finite nonempty array')
    a = np.broadcast_to(np.asarray(threshold,dtype=float),(z.shape[1],)).copy()
    if np.any(a<=0) or not np.all(np.isfinite(a)):
        raise ValueError('Huber thresholds must be finite and positive')
    lo, hi = z.min(axis=0), z.max(axis=0)
    answer = z.mean(axis=0)
    exact_mean = np.max(np.abs(z-answer),axis=0)<=a
    flat = np.zeros(z.shape[1],dtype=bool)
    if len(z)%2==0:
        order = np.partition(z,[len(z)//2-1,len(z)//2],axis=0)
        left, right = order[len(z)//2-1], order[len(z)//2]
        flat = right-left>=2*a
        answer[flat] = .5*(left[flat]+right[flat])
    active = ~(exact_mean|flat)
    if np.any(active):
        za, aa = z[:,active], a[active]
        lower, upper = lo[active].copy(), hi[active].copy()
        for _ in range(iterations):
            midpoint = lower+.5*(upper-lower)
            score = np.clip(za-midpoint,-aa,aa).sum(axis=0)
            positive = score>0
            lower = np.where(positive,midpoint,lower)
            upper = np.where(positive,upper,midpoint)
        answer[active] = lower+.5*(upper-lower)
    return float(answer[0]) if vector else answer


def spatial_median(x, *, tolerance=1e-9, maxiter=1000):
    """Modified Weiszfeld iteration, with a check at data-point iterates."""
    x = np.asarray(x,dtype=float)
    center = x.mean(axis=0)
    scale = max(1.,float(np.median(np.linalg.norm(x-center,axis=1))))
    eps = np.finfo(float).eps*scale*16
    converged = False
    for iteration in range(1,maxiter+1):
        residual = x-center
        distance = np.linalg.norm(residual,axis=1)
        nonzero = distance>eps
        zeros = int(np.sum(~nonzero))
        if not np.any(nonzero):
            converged = True
            break
        weights = 1./distance[nonzero]
        step = (x[nonzero]*weights[:,None]).sum(axis=0)/weights.sum()
        if zeros:
            norm_gradient = float(np.linalg.norm((residual[nonzero]*weights[:,None]).sum(axis=0)))
            if norm_gradient <= zeros:
                converged = True
                break
            mixing = zeros/norm_gradient
            step = (1.-mixing)*step+mixing*center
        movement = float(np.linalg.norm(step-center))
        center = step
        if movement<=tolerance*scale:
            converged = True
            break
    residual = x-center
    distance = np.linalg.norm(residual,axis=1)
    nonzero = distance>eps
    gradient = (residual[nonzero]/distance[nonzero,None]).sum(axis=0)
    stationarity = max(0.,float(np.linalg.norm(gradient))-int(np.sum(~nonzero)))/len(x)
    return center,dict(converged=bool(converged),iterations=iteration,
                       normalized_stationarity=stationarity)


def class_moments(x, config=None):
    """Exact revised Huber trace and the original trace on one fitting class.

    A1=s_max and A2=sqrt(8)*s_max^2, with s_max the maximum marginal MAD
    divided by the MAD of a covariance-standardized t5 reference. This is a
    prespecified, training-only practical rule, not a proven moment bound.
    """
    cfg = _settings(config)
    x = np.asarray(x,dtype=float)
    n,p = x.shape
    if n<2:
        raise ValueError('Each fitting class needs at least two observations')
    mean = x.mean(axis=0)
    centered = x-mean
    ordinary = centered.T@centered/(n-1)
    median, median_diagnostic = spatial_median(x,
        tolerance=cfg['spatial_median_tol'],maxiter=cfg['spatial_median_maxiter'])
    w = x-median
    norm = np.linalg.norm(w,axis=1)
    u = np.divide(w,norm[:,None],out=np.zeros_like(w),where=norm[:,None]>0)
    shape = (u.T@u)/n
    marginal_mad = np.median(np.abs(w-np.median(w,axis=0)),axis=0)
    max_mad = float(np.max(marginal_mad))
    scale = max_mad/_T5_MAD
    scale_fallback = False
    if scale<=np.finfo(float).eps*max(1.,float(np.max(np.abs(w)))):
        # Only an explicit degeneracy fallback for a zero MAD pilot; the
        # covariance estimator itself is still the stated Huber construction.
        scale = max(float(np.sqrt(np.max(np.mean(w*w,axis=0)))),np.finfo(float).eps)
        scale_fallback = True
    logp = float(np.log(max(p,2)))
    a1_constant = float(cfg['huber_a1_multiplier']*scale)
    a2_constant = float(cfg['huber_a2_multiplier']*np.sqrt(8.)*scale**2)
    a1 = a1_constant*np.sqrt(n/logp)
    a2 = a2_constant*(n/logp)**(2./(2.+cfg['huber_delta']))
    first = huber_location(w,a1)
    second = huber_location(w*w,a2)
    variance = np.maximum(second-first*first,0.)
    trace_huber = float(variance.sum())
    trace_original = float(np.trace(ordinary))
    diagnostics = dict(n=n,p=p,spatial_median=median_diagnostic,
        huber_delta=float(cfg['huber_delta']),reference_distribution='covariance-standardized t5',
        reference_MAD=_T5_MAD,pilot_max_MAD=max_mad,pilot_scale=scale,
        pilot_scale_fallback=scale_fallback,A1=a1_constant,A2=a2_constant,
        threshold_first=float(a1),threshold_second=float(a2),
        trace_huber=trace_huber,trace_original=trace_original,
        projected_variances=int(np.sum(second-first*first<0)),
        clipped_first_fraction=float(np.mean(np.abs(w-first)>a1)),
        clipped_second_fraction=float(np.mean(np.abs(w*w-second)>a2)))
    return dict(n=n,mean=mean,median=median,sample=ordinary,shape=shape,
        huber=trace_huber*shape,original_trace=trace_original*shape,
        trace_huber=trace_huber,trace_original=trace_original,
        huber_first=first,huber_second=second,huber_variances=variance,
        diagnostics=diagnostics)


def _entry(x,y,cfg):
    key = (_array_key(x,y),json.dumps(cfg,sort_keys=True))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    groups = [class_moments(x[y==label],cfg) for label in (0,1)]
    value = dict(groups=groups,D={},beta={},cores={})
    _CACHE[key] = value
    while len(_CACHE)>int(cfg['cache_datasets']):
        _CACHE.popitem(last=False)
    return value


def _fit_d(entry,family,rho,cfg):
    key = (family,float(rho))
    if key in entry['D']:
        return entry['D'][key]
    groups = entry['groups']
    s1,s2 = groups[0][family],groups[1][family]
    lzero = float(np.max(np.abs(s1-s2)))
    # The two sign-covariance families sometimes differ by the SAME scalar
    # in both classes. Transfer the primal/dual pair algebraically and verify
    # the full target problem. This never shares their statistical CV scores.
    other = {'huber':'original_trace','original_trace':'huber'}.get(family)
    if other is not None and (other,float(rho)) in entry['D']:
        source=entry['D'][(other,float(rho))]
        if source.status in _OK_D:
            denominators=[float(np.trace(g[other])) for g in groups]
            if min(denominators)>0:
                ratios=[float(np.trace(g[family]))/v for g,v in zip(groups,denominators)]
                scale=ratios[0]
                if scale>0 and abs(ratios[1]/scale-1.)<1e-12:
                    a=source.x/scale
                    source_dual=source.metadata.get('dual')
                    if source_dual is not None or not np.any(source.x):
                        yy=np.zeros_like(a) if source_dual is None else source_dual/(scale*scale)
                        yy=yy/max(1.,float(np.max(np.abs(d_operator(yy,s1,s2)))))
                        residual=float(np.max(np.abs(d_operator(a,s1,s2)-s1+s2)))
                        value=float(np.abs(a).sum())
                        lower=max(0.,float(-np.sum((s1-s2)*yy)-rho*lzero*np.abs(yy).sum()))
                        gap=abs(value-lower)/max(1.,value,abs(lower))
                        if residual-rho*lzero<=1e-8*max(1.,lzero) and gap<=cfg['solver_tolerance']:
                            result=SolveResult(a,'certified_rescaling',0,value,residual,
                                max(0.,residual-rho*lzero),lzero,0.,lower,gap,
                                dict(dual=yy,lambda_value=float(rho*lzero),
                                     source_family=other,common_covariance_scale=float(scale),
                                     full_unrestricted_certificate=True,attempts=[]))
                            entry['D'][key]=result
                            return result
    # Compute only the preceding declared path points needed for a reliable
    # same-parameter refit.  These do not change candidate selection.
    warm = None
    warm_dual = None
    for previous in cfg['rho_D']:
        if previous<=rho+1e-14:
            break
        fit = _fit_d(entry,family,previous,cfg)
        if fit.status in _OK_D and np.any(fit.x):
            warm = fit.x
            warm_dual = fit.metadata.get('dual')
    started = perf_counter()
    if rho<=.100000000001:
        result=solve_d_certified(s1,s2,rho*lzero,tol=cfg['solver_tolerance'],
            initial=warm,dual_initial=warm_dual,
            pdhg_iterations=cfg['solver_pdhg_iterations'],balance=cfg['solver_pdhg_balance'],
            face_max_trials=cfg['solver_face_max_trials'],face_max_basis=cfg['solver_face_max_basis'],
            lp_time_limit=cfg['solver_time_limit'],lp_retry_time_limit=cfg['solver_retry_time_limit'],
            max_columns=min(len(s1)*(len(s1)+1)//2,int(cfg['solver_max_columns'])),
            max_rounds=int(cfg['solver_max_rounds']),batch_size=int(cfg['solver_batch_size']),
            max_matrix_entries=int(cfg['solver_max_matrix_entries']))
        result.metadata['lambda_value']=float(rho*lzero)
        result.metadata['fit_seconds_including_retry']=float(perf_counter()-started)
        result.metadata['attempts']=[dict(status=result.status,seconds=result.seconds,
            objective=result.objective,relative_gap=result.relative_gap,violation=result.violation,
            engine='certified_PDHG_active_face_then_LP',
            pdhg_stages=result.metadata.get('pdhg_stages',[]),
            fallback_lp_attempts=result.metadata.get('fallback_lp_attempts',[]))]
        entry['D'][key]=result
        return result
    kwargs = dict(tol=cfg['solver_tolerance'],batch_size=cfg['solver_batch_size'],
        max_columns=min(len(s1)*(len(s1)+1)//2,int(cfg['solver_max_columns'])),
        max_rounds=int(cfg['solver_max_rounds']),initial_support=warm,
        generate_rows=True,max_matrix_entries=int(cfg['solver_max_matrix_entries']))
    first = solve_d_column_generation(s1,s2,rho*lzero,
        time_limit=float(cfg['solver_time_limit']),lp_method='highs-ipm',**kwargs)
    attempts = [dict(status=first.status,seconds=float(first.seconds),
                     objective=float(first.objective),relative_gap=float(first.relative_gap),
                     violation=float(first.violation),lp_method='highs-ipm',
                     lp_failures=first.metadata.get('lp_failures',[]))]
    result = first
    if first.status not in _OK_D and cfg['solver_retry_time_limit']>0:
        if np.all(np.isfinite(first.x)) and np.any(first.x):
            kwargs['initial_support'] = first.x
        retry = solve_d_column_generation(s1,s2,rho*lzero,
            time_limit=float(cfg['solver_retry_time_limit']),lp_method='highs-ds',**kwargs)
        attempts.append(dict(status=retry.status,seconds=float(retry.seconds),
            objective=float(retry.objective),relative_gap=float(retry.relative_gap),
            violation=float(retry.violation),lp_method='highs-ds',
            lp_failures=retry.metadata.get('lp_failures',[])))
        result = retry
    result.metadata['attempts'] = attempts
    result.metadata['lambda_value'] = float(rho*lzero)
    result.metadata['fit_seconds_including_retry'] = float(perf_counter()-started)
    entry['D'][key] = result
    return result


def _fit_beta(entry,family,location,rho,cfg):
    key = (family,location,float(rho))
    if key in entry['beta']:
        return entry['beta'][key]
    g0,g1 = entry['groups']
    if family=='pooled':
        covariance = ((g0['n']-1)*g0['sample']+(g1['n']-1)*g1['sample'])/(g0['n']+g1['n']-2)
    else:
        covariance = g1[family]
    difference = g1[location]-g0[location]
    lzero = float(np.max(np.abs(difference)))
    result = solve_beta_lp(covariance,difference,rho*lzero,
                           time_limit=float(cfg['solver_time_limit']))
    result.metadata['lambda_value'] = float(rho*lzero)
    entry['beta'][key] = result
    return result


@dataclass
class _QuadraticCore:
    D: np.ndarray
    logdet: float
    minimum_eigenvalue: float
    floor_count: int
    _last_key: str|None = None
    _last_quad: np.ndarray|None = None

    def quadratic(self,x):
        key = _array_key(x)
        if key!=self._last_key:
            self._last_quad = (np.einsum('ij,ij->i',x@self.D,x)
                               if np.any(self.D) else np.zeros(len(x)))
            self._last_key = key
        return self._last_quad


@dataclass
class DiscriminantModel:
    core: _QuadraticCore
    linear: np.ndarray
    intercept: float
    cutoff: float = 1e-6

    def decision_function(self,x):
        x = np.asarray(x,dtype=float)
        return self.core.quadratic(x)+x@self.linear+self.intercept

    def predict(self,x):
        return (self.decision_function(x)<=self.cutoff).astype(np.int8)


def _core(entry,family,rho,fit,cfg):
    key = (family,float(rho))
    if key in entry['cores']:
        return entry['cores'][key]
    dd = .5*(fit.x+fit.x.T)
    if cfg['coefficient_rounding']>0:
        dd = dd.copy()
        dd[np.abs(dd)<cfg['coefficient_rounding']] = 0.
    s1 = entry['groups'][0][family]
    if np.any(dd):
        es,vs = np.linalg.eigh(s1)
        sq = (vs*np.sqrt(np.maximum(es,0.)))@vs.T
        bb = np.eye(len(s1))+sq@dd@sq
        eigen = np.linalg.eigvalsh(.5*(bb+bb.T))
        floor = cfg['determinant_floor']
        component = _QuadraticCore(dd,float(np.log(np.maximum(eigen,floor)).sum()),
                                  float(eigen[0]),int(np.sum(eigen<floor)))
    else:
        component = _QuadraticCore(dd,0.,1.,0)
    entry['cores'][key] = component
    return component


def _number(value):
    return format(float(value),'.8g')


def _json_safe(value):
    if isinstance(value,dict):
        return {key:_json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value,np.generic):
        return value.item()
    return value


def fit_path(X,y,method,seed,config=None,selected_id=None):
    """Fit the fixed training-only path; root performs stratified fivefold CV.

    SLDA is pooled-covariance linear Dantzig discrimination by default, with
    independent tuning. slda_covariance='class2' provides the legacy linear
    ablation; it is explicitly recorded and does not share SDAR's CV choice.
    """
    started = perf_counter()
    if method not in METHODS:
        raise ValueError('Unknown method '+str(method))
    x,y = np.asarray(X,dtype=float),np.asarray(y)
    if x.ndim!=2 or y.shape!=(len(x),) or not np.all(np.isfinite(x)):
        raise ValueError('X must be finite n by p and y a conformable vector')
    if not np.array_equal(np.unique(y),np.array([0,1])):
        raise ValueError('Both labels 0 and 1 are required')
    cfg = _settings(config)
    entry = _entry(x,y,cfg)
    g0,g1 = entry['groups']
    if method in ('SDAR','SLDA'):
        family,location = 'sample','mean'
    elif method=='SM--OCov':
        family,location = 'sample','median'
    elif method=='SSQDA-original-trace':
        family,location = 'original_trace','median'
    else:
        family,location = 'huber',('mean' if method=='OM--SSCov' else 'median')
    is_linear = method=='SLDA'
    beta_family = ('pooled' if cfg['slda_covariance']=='pooled' else 'sample') if is_linear else family
    candidates=[]
    for rho_d in ((1.,) if is_linear else cfg['rho_D']):
        for rho_b in cfg['rho_beta']:
            cid = ('b'+_number(rho_b) if is_linear else 'd'+_number(rho_d)+'_b'+_number(rho_b))
            if selected_id is None or cid==selected_id:
                candidates.append((cid,rho_d,rho_b))
    if not candidates:
        raise ValueError('selected_id is not in the declared candidate grid')
    output=[]
    for cid,rho_d,rho_b in candidates:
        params=dict(rho_D=None if is_linear else float(rho_d),rho_beta=float(rho_b),
            covariance=beta_family if is_linear else family,location=location,
            huber_delta=float(cfg['huber_delta']) if family=='huber' else None,
            huber_A1_multiplier=float(cfg['huber_a1_multiplier']) if family=='huber' else None,
            huber_A2_multiplier=float(cfg['huber_a2_multiplier']) if family=='huber' else None)
        if not is_linear:
            dfit = _fit_d(entry,family,rho_d,cfg)
            dd_diagnostic=dict(status=dfit.status,lambda_value=dfit.metadata['lambda_value'],
                lambda_zero=float(dfit.lambda_zero),objective=float(dfit.objective),
                dual_lower=float(dfit.dual_lower),relative_gap=float(dfit.relative_gap),
                residual=float(dfit.residual_max),violation=float(dfit.violation),
                attempts=dfit.metadata.get('attempts',[]))
            if dfit.status not in _OK_D:
                output.append(dict(candidate_id=cid,params=params,
                    status='D_'+dfit.status,model=None,diagnostics=dict(D=dd_diagnostic)))
                continue
            component = _core(entry,family,rho_d,dfit,cfg)
        else:
            component = _QuadraticCore(np.zeros((x.shape[1],x.shape[1])),0.,1.,0)
            dd_diagnostic = dict(status='fixed_zero_linear_model',lambda_value=None,
                                 relative_gap=0.,violation=0.)
        bfit = _fit_beta(entry,beta_family,location,rho_b,cfg)
        beta_diagnostic=dict(status=bfit.status,lambda_value=bfit.metadata['lambda_value'],
            lambda_zero=float(bfit.lambda_zero),objective=float(bfit.objective),
            residual=float(bfit.residual_max),violation=float(bfit.violation),
            relative_gap=float(bfit.relative_gap))
        if bfit.status not in _OK_BETA:
            output.append(dict(candidate_id=cid,params=params,status='beta_'+bfit.status,
                model=None,diagnostics=dict(D=dd_diagnostic,beta=beta_diagnostic)))
            continue
        beta = bfit.x.copy()
        if cfg['coefficient_rounding']>0:
            beta[np.abs(beta)<cfg['coefficient_rounding']] = 0.
        mu0,mu1 = g0[location],g1[location]
        linear = -2.*(component.D@mu0+beta)
        intercept = float(mu0@component.D@mu0+beta@(mu0+mu1)-component.logdet)
        model = DiscriminantModel(component,linear,intercept,float(cfg['decision_cutoff']))
        diagnostic=dict(D=dd_diagnostic,beta=beta_diagnostic,
            D_zero=bool(not np.any(component.D)),beta_zero=bool(not np.any(beta)),
            D_nnz=int(np.sum(np.abs(component.D)>1e-7)),beta_nnz=int(np.sum(np.abs(beta)>1e-6)),
            D_frobenius=float(np.linalg.norm(component.D)),
            determinant_min_eigenvalue=component.minimum_eigenvalue,
            determinant_floor_count=component.floor_count,
            class_moments=[g0['diagnostics'],g1['diagnostics']],
            slda_covariance=cfg['slda_covariance'] if is_linear else None,
            coefficient_rounding=float(cfg['coefficient_rounding']),
            random_seed=int(seed),fitting_only=True,
            elapsed_fit_path_seconds=float(perf_counter()-started))
        output.append(dict(candidate_id=cid,params=params,status='ok',model=model,
                           diagnostics=diagnostic))
    for candidate in output:
        candidate['diagnostics'].update(implementation_version=IMPLEMENTATION_VERSION,
                                         source_sha256=_SOURCE_HASHES)
        candidate['diagnostics']=_json_safe(candidate['diagnostics'])
    return output
