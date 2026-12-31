"""Certify small vector Dantzig radii that the initial timed screen missed."""
import hashlib
import warnings

import numpy as np
from scipy import linalg, optimize

from correlated200.certified_weak_folds import LOCATIONS
from correlated200.weak_d_proof import EPS, _ClassNull
from correlated200.huber_center_bound import median_error


def lower_radius(x, y, entry, location):
    """A lower bound for min_b ||S_1 b-delta||_infty in the original units."""
    groups=entry["groups"]
    rows=x[y==1]
    target=groups[1][location]-groups[0][location]
    maximum=float(np.max(abs(target)))
    if maximum==0:
        return None
    null=_ClassNull(rows,affine=True)
    # The ordinary and spatial-sign class scatters both map into the span
    # of the within-class contrasts. The multipliers of this Chebyshev LP
    # supply a proposed annihilating vector, checked separately below.
    u=linalg.qr(null.f.T,mode="economic",check_finite=False)[0]
    p,rank=u.shape
    if p<=rank:
        return None
    ineq=np.c_[np.vstack((u,-u)),-np.ones(2*p)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",optimize.OptimizeWarning)
        fit=optimize.linprog(np.r_[np.zeros(rank),1.],A_ub=ineq,
                            b_ub=np.r_[target,-target],
                            bounds=[(None,None)]*rank+[(0.,None)],method="highs-ds",
                            options={"threads":1,"time_limit":90.})
    if not fit.success:
        return None
    h=fit.ineqlin.marginals[:p]-fit.ineqlin.marginals[p:]
    mass=float(np.sum(abs(h)))
    if not mass:
        return None
    correction=float(null.correction(h[:,None]))
    error=8*p*EPS*max(1.,np.max(abs(x)))
    if location=="median":
        try:
            error+=sum(median_error(x[y==k],g) for k,g in enumerate(groups))
        except ArithmeticError:
            return None
    lower=((abs(target@h)-8*p*EPS*mass*maximum-correction*maximum)/
           (mass*(1+8*p*EPS)+correction)-2*error)
    if not np.isfinite(lower) or lower<=0:
        return None
    digest=hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
    return dict(certified=True,lower_radius=float(lower),lambda_zero=maximum,
                kernel_correction_l1=correction,factor_sha256=digest,
                target_max_error=float(error),certificate="vector_empirical_affine_farkas",
                witness_solver="class_contrast_range_chebyshev")


def repair(state, catalogues, splits, settings, module):
    """Replay strict exclusions on a resumed or newly stalled validation grid."""
    pending=set(state.get("numerical_beta",{}))|set(state.get("numerical_beta_retries",{}))
    if not pending:
        return False
    remaining=set()
    for key in pending:
        m,r,f=key.split("|")
        if any(c.rho_b==float(r) and c.candidate_id not in state["invalid"].get(m,{})
               for c in catalogues[m]):
            remaining.add((m,int(f)))
    revised=False
    checked=state.setdefault("beta_chebyshev_folds",{})
    for method,f in sorted(remaining):
        key=f"{method}|{f}"
        excluded=state["invalid"].setdefault(method,{})
        candidates=[c for c in catalogues[method] if c.candidate_id not in excluded]
        if not any(f"{method}|{c.rho_b:g}|{f}" in pending for c in candidates):
            continue
        if key not in checked:
            x,y,_,_=splits[f]
            proof=lower_radius(x,y,module._entry(x,y,settings),LOCATIONS[method])
            if proof is None:
                continue
            checked[key]=proof
        proof=checked[key]
        z=proof["lambda_zero"]
        invalid=[c for c in candidates if proof["lower_radius"]>c.rho_b*z+1e-8*max(1.,z)]
        if invalid:
            revised=True
            for c in invalid:
                excluded[c.candidate_id]=[f,"beta_infeasible_Farkas"]
            state.setdefault("beta_proofs",[]).append(
                dict(method=method,fold=f,rho_beta=sorted({c.rho_b for c in invalid}),proof=proof))
    return revised
