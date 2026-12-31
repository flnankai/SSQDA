"""In-memory version of the archive's exact Dantzig CV screening and refit."""
import time
import numpy as np


def final_diagnostics(diagnostics):
    def subset(source, fields):
        return {k:source.get(k) for k in fields}
    out=subset(diagnostics,("D_zero","D_nnz","beta_zero","beta_nnz","determinant_min_eigenvalue","determinant_floor_count"))
    out["D"]=subset(diagnostics["D"],("status","lambda_value","lambda_zero","relative_gap","violation"))
    return out


def fit_screened(module, methods, X, y, folds, seed, cfg):
    from common import metrics
    from run_ssqda_screened_v3 import catalogue, best_complete, bound_proof, certify_candidates
    from certify_cv_selections import analyze_cv

    options = dict(cfg,cache_datasets=6)
    options.setdefault("solver_pdhg_iterations",(5000,20000,50000,100000,200000,500000))
    if isinstance(options.get("ssqda"),dict):
        options["ssqda"] = dict(options["ssqda"],cache_datasets=6)
    settings = module._settings(options)
    states = {m:catalogue(m,settings) for m in methods}
    data = [(X[tr],y[tr],X[va],y[va]) for tr,va in folds]
    nfold = len(data)
    timers = dict.fromkeys(methods,0.)
    incumbents = dict.fromkeys(methods)
    for stage in [None,*[r for r in settings["rho_D"] if r<=.100000000001]]:
        for f,(xf,yf,xv,yv) in enumerate(data):
            for m in methods:
                tick=time.monotonic()
                for c in states[m]:
                    if stage is None and c.rho_d is not None and c.rho_d<=.100000000001:
                        continue
                    if stage is not None and stage!=c.rho_d:
                        continue
                    if stage is not None and bound_proof(c,incumbents[m],nfold):
                        continue
                    result, = module.fit_path(xf,yf,m,(seed+1009*f)%(2**32-1),config=options,selected_id=c.candidate_id)
                    if result["candidate_id"]!=c.candidate_id or result["params"]!=c.params:
                        raise ValueError("Candidate grid changed")
                    row=dict(method=m,candidate_id=c.candidate_id,fold=f,status=result["status"],mistakes=None)
                    if result["status"]=="ok":
                        pred = np.asarray(result["model"].predict(xv))
                        metrics(yv,pred)
                        row["mistakes"]=int(np.sum(pred!=yv))
                    c.rows[f]=row
                    if len(c.rows)==nfold:
                        incumbents[m]=best_complete(states[m],nfold)
                timers[m]+=time.monotonic()-tick
    cert=certify_candidates(states,nfold)
    records=[r for candidates in states.values() for c in candidates for r in c.rows.values()]
    order={m:[c.candidate_id for c in candidates] for m,candidates in states.items()}
    independent=analyze_cv(records,order,[len(v) for _,v in folds])
    if not (cert["all_selections_certified"] and independent["all_selections_certified"]):
        unresolved={m:c["unresolved_candidates"] for m,c in cert["methods"].items() if c["unresolved_candidates"]}
        raise RuntimeError(f"Uncertified Dantzig choices: {unresolved}")
    output=[]
    for m in methods:
        best=best_complete(states[m],nfold)
        if independent["methods"][m]["incumbent"]!=cert["methods"][m]["incumbent"]:
            raise ValueError("Independent Dantzig minimizers disagree")
        tick=time.monotonic()
        result,=module.fit_path(X,y,m,seed,config=options,selected_id=best.candidate_id)
        if result["status"]!="ok":
            raise RuntimeError(f"Dantzig refit failure {m}/{best.candidate_id}: {result['status']}")
        incomplete=sum(not c.is_complete(nfold) for c in states[m])
        row=dict(method=m,status="ok",selected_candidate=best.candidate_id,selected_params=result["params"],
            cv_error=best.observed_errors()/len(y),cv_candidate_count=len(states[m]),cv_invalid_candidates=incomplete,
            cv_bound_pruned_candidates=incomplete,cv_selection_certified=True,
            cv_numerical_failed_candidates=sum(any(r["status"]!="ok" for r in c.rows.values()) for c in states[m]),
            elapsed_fit_seconds=timers[m]+time.monotonic()-tick,final_diagnostics=final_diagnostics(result["diagnostics"]))
        output.append((row,result["model"]))
    return output
