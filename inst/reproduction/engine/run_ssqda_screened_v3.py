"""Grid order and loss bounds for the shared five-fold classification paths."""
from __future__ import annotations

from dataclasses import dataclass,field

import methods_ssqda as module

DRIVER_VERSION='20261108-exact-CV-screening-v3-main-and-repair500k'

def strictly_loses(lower_bound,original_index,incumbent_error,incumbent_index):
    """Strict lexicographic comparison of integer errors and original order."""
    return (int(lower_bound),int(original_index))>(int(incumbent_error),int(incumbent_index))


@dataclass
class Candidate:
    candidate_id:str
    original_index:int
    rho_d:float|None
    rho_b:float
    params:dict
    rows:dict=field(default_factory=dict)
    pruning_proof:dict|None=None

    def successful_folds(self):
        return sorted(f for f,r in self.rows.items() if r['status']=='ok')

    def observed_errors(self):
        return sum(int(self.rows[f]['mistakes']) for f in self.successful_folds())

    def is_complete(self,fold_count):
        return self.successful_folds()==list(range(fold_count))


def _params(method,rho_d,rho_b,cfg):
    if method in ('SDAR','SLDA'):
        family,location='sample','mean'
    elif method=='SM--OCov':
        family,location='sample','median'
    elif method=='SSQDA-original-trace':
        family,location='original_trace','median'
    else:
        family,location='huber','mean' if method=='OM--SSCov' else 'median'
    covariance=('pooled' if cfg['slda_covariance']=='pooled' else 'sample') if method=='SLDA' else family
    return dict(rho_D=rho_d,rho_beta=float(rho_b),covariance=covariance,location=location,
        huber_delta=float(cfg['huber_delta']) if family=='huber' else None,
        huber_A1_multiplier=float(cfg['huber_a1_multiplier']) if family=='huber' else None,
        huber_A2_multiplier=float(cfg['huber_a2_multiplier']) if family=='huber' else None)


def catalogue(method,cfg):
    output=[]
    for rho_d in ((None,) if method=='SLDA' else cfg['rho_D']):
        for rho_b in cfg['rho_beta']:
            cid=('b'+module._number(rho_b) if rho_d is None else
                 'd'+module._number(rho_d)+'_b'+module._number(rho_b))
            output.append(Candidate(cid,len(output),rho_d,rho_b,
                                    _params(method,rho_d,rho_b,cfg)))
    return output


def best_complete(candidates,fold_count):
    completed=[c for c in candidates if c.is_complete(fold_count)]
    return min(completed,key=lambda c:(c.observed_errors(),c.original_index)) if completed else None


def bound_proof(candidate,incumbent,fold_count):
    if incumbent is None or not incumbent.is_complete(fold_count):
        return None
    lower=candidate.observed_errors()
    if not strictly_loses(lower,candidate.original_index,
                          incumbent.observed_errors(),incumbent.original_index):
        return None
    success=candidate.successful_folds()
    return dict(candidate_id=candidate.candidate_id,
        candidate_original_index=candidate.original_index,
        observed_successful_folds=success,observed_mistakes_lower_bound=lower,
        unknown_folds=[f for f in range(fold_count) if f not in success],
        incumbent_candidate_id=incumbent.candidate_id,
        incumbent_original_index=incumbent.original_index,
        incumbent_total_mistakes=incumbent.observed_errors(),
        incumbent_successful_folds=incumbent.successful_folds(),
        comparison='lexicographic_strictly_worse',
        no_unknown_error_imputation=True)

def certify_candidates(states,fold_count):
    """Recompute the sufficient and sharp nonnegative-error certificate."""
    methods={}
    all_certified=True
    for method,candidates in states.items():
        incumbent=best_complete(candidates,fold_count)
        bounds=[];unresolved=[]
        for candidate in candidates:
            success=candidate.successful_folds()
            complete=candidate.is_complete(fold_count)
            proof=None if complete else bound_proof(candidate,incumbent,fold_count)
            status='complete_valid' if complete else ('bound_excluded' if proof else 'unresolved')
            if status=='unresolved':unresolved.append(candidate.candidate_id)
            bounds.append(dict(candidate_id=candidate.candidate_id,
                candidate_original_index=candidate.original_index,status=status,
                successful_folds=success,
                observed_mistakes_lower_bound=candidate.observed_errors(),
                unknown_folds=[f for f in range(fold_count) if f not in success],proof=proof))
        certified=incumbent is not None and not unresolved
        all_certified&=certified
        methods[method]=dict(selection_certified=certified,
            incumbent=None if incumbent is None else dict(candidate_id=incumbent.candidate_id,
                candidate_original_index=incumbent.original_index,
                total_mistakes=incumbent.observed_errors(),successful_folds=incumbent.successful_folds()),
            candidate_bounds=bounds,unresolved_candidates=unresolved)
    return dict(producer=DRIVER_VERSION,all_selections_certified=all_certified,
                all_final_fits_ok=None,methods=methods,
                unknown_errors_are_not_imputed=True,
                tie_rule='minimum total integer mistakes, then original complete-grid index')
