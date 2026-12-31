"""Record weak direct-D grid exclusions backed by a training-fold Farkas proof."""
from importlib.util import find_spec
import math

import numpy as np


LOCATIONS={"SSQDA-Huber":"median","OM--SSCov":"mean","SDAR":"mean","SM--OCov":"median"}


def apply_beta(job,state,catalogues,splits,settings,module):
    if (state.get("beta_protocol")==2 and all(record["proof"].get("certificate")=="vector_empirical_affine_farkas"
        for record in state.get("beta_proofs",[]))) or find_spec("weak_d_proof") is None:
        return
    import weak_d_proof
    if not hasattr(weak_d_proof,"beta_bounds"):
        return
    # Restore candidates for which an older solver reported bare LP status 2.
    # The earlier, already-scored validation folds remain available to resume.
    for excluded in state["invalid"].values():
        for cid,(_,reason) in list(excluded.items()):
            if reason in ("beta_lp_status_2","beta_infeasible_Farkas"):
                del excluded[cid]
    # Previously cached refits were selected under those older exclusions.
    state["final"]={}
    family=job[2]
    proofs=[]
    for f,(xf,yf,_,_) in enumerate(splits):
        e=module._entry(xf,yf,settings)
        found=weak_d_proof.beta_bounds(xf,yf,e,family)
        for method,candidates in catalogues.items():
            loc=LOCATIONS[method]
            p=found.get(loc)
            if not p or p.get("certified") is not True:continue
            g0,g1=e["groups"]
            lzero=float(np.max(abs(g1[loc]-g0[loc])))
            if (not math.isclose(p["lambda_zero"],lzero,abs_tol=1e-14,rel_tol=1e-13) or
                    not math.isfinite(p["lower_radius"])):raise ValueError("Invalid linear lower bound")
            excluded=state["invalid"].setdefault(method,{})
            newly=[c for c in candidates if c.candidate_id not in excluded and
                   p["lower_radius"]>c.rho_b*lzero+1e-8*max(1.,lzero)]
            if not newly:continue
            for c in newly:excluded[c.candidate_id]=[f,"beta_infeasible_Farkas"]
            proofs.append(dict(method=method,fold=f,rho_beta=sorted({c.rho_b for c in newly}),proof=p))
    state["beta_proofs"]=proofs
    state["beta_protocol"]=2
