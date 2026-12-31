"""Training-only selection for SSQDA, OM--SSCov, SDAR and SM--OCov."""
from time import perf_counter
import base64
import hashlib
import json
import zlib

import numpy as np
import records as engine
from correlated200.certified_weak_folds import LOCATIONS
from correlated400.certified_weak_folds import apply_proof, apply_beta


def _full_rank(job, state, catalogues, splits, settings, module):
    # Both class scatters are positive definite here (160 observations per
    # class per fold). Check this on the data before bypassing singular-scatter
    # Farkas routines. All D and beta constraints then admit exact solutions.
    if state.get("banded_full_rank"):
        return
    family = job[2]
    for x, y, _, _ in splits:
        entry = module._entry(x, y, settings)
        for group in entry["groups"]:
            np.linalg.cholesky(group[family])
    state["banded_full_rank"] = True


GROUPS={"huber":("SSQDA-Huber","OM--SSCov"),"sample":("SDAR","SM--OCov")}


class MatrixLimit(Exception):
    """This fold and quadratic penalty exhausted the configured graph budget."""


def bounded_d(entry,family,rho,tag,state,seconds,design):
    key="/".join(map(str,tag))
    if key in state.get("matrix_limits",{}):
        return "limit"
    try:
        result=_get_d(entry,family,rho,tag,state,seconds,design)
    except MatrixLimit as exc:
        state.setdefault("matrix_limits",{})[key]=exc.args[0]
        return "limit"
    return "resume" if result is None else "ok"


def _settings(mod):
    from common import CONFIG
    opts=dict(CONFIG.get("method_options",{}),cache_datasets=6)
    if isinstance(opts.get("ssqda"),dict):opts["ssqda"]=dict(opts["ssqda"],cache_datasets=6)
    return opts,mod._settings(opts)


def _blank(job,meta,cfg):
    sig=hashlib.sha256(engine.json_text([job,meta,cfg]).encode()).hexdigest()
    return dict(signature=sig,folds={},invalid={},final={},elapsed=0.)


def _encode(a):
    a=np.ascontiguousarray(a)
    return [a.dtype.str,list(a.shape),base64.b64encode(a.tobytes()).decode("ascii")]


def _decode(value,shape):
    kind,dims,data=value
    if tuple(dims)!=tuple(shape) or kind not in ("<f4","<f8"):raise ValueError("Invalid solver array header")
    a=np.frombuffer(base64.b64decode(data,validate=True),dtype=kind).reshape(shape)
    if not np.isfinite(a).all():raise ValueError("Nonfinite solver array")
    return a


def _get_d(e,family,rho,tag,st,seconds,design):
    from accelerated_graph import solve as graph
    from fast_dantzig import solve as quick,envelope_result
    from image_solver import solve as local
    key=(family,rho)
    if key in e["D"]:return e["D"][key]
    a,b=(g[family] for g in e["groups"])
    lam=rho*np.max(abs(a-b)); tol=1e-6
    n=len(a)
    sig=hashlib.sha256(a.tobytes()+b.tobytes()+float(lam).hex().encode()).hexdigest()
    retries=st.setdefault("retries",{})
    legacy=st.pop("retry",None)
    if legacy:
        retries["/".join(map(str,legacy["tag"]))]=legacy
    tag_text="/".join(map(str,tag))
    retry=retries.get(tag_text,{})
    active=bool(retry)
    if active and retry["signature"]!=sig:raise ValueError("Changed covariances or D constraint")
    fit=None
    if rho==1.:
        z=np.zeros_like(a)
        fit=envelope_result(a,b,lam,z,z,tol,perf_counter(),"zero")
    if fit is None and not active:
        seed_pair=(None,None)
        if n>=300 and rho>=.1:
            anchor=st.get("anchors",{}).get(str(tag[0]))
            if anchor is not None and anchor["rho"]>rho:
                seed_pair=_decode(anchor["pair"],(2,n,n))
        fit=quick(a,b,lam,tol=tol,seconds=2.8 if seed_pair[0] is not None else 1.2,
                  warm=seed_pair[0],dual_warm=seed_pair[1])
        if fit is None and n>=300 and rho>=.1:
            from correlated400.dtrace_seed import fit as predict_face
            fit=predict_face(a,b,lam,tol=tol,warm=seed_pair[0],seconds=5.)
        if fit is None and rho>=.2:
            fit=local(a,b,lam,tol=tol,seconds=4.)
    if (fit is None and n == 100 and rho <= .1000000001
            and retry.get("attempts") == 2 and getattr(design, "matrix_max_iterations", None) != 100):
        from correlated_t3.graph_dantzig import solve as packed_graph
        fit = packed_graph(a, b, lam, seconds=max(180., seconds))
    if (fit is None and n >= 200 and retry.get("attempts") == 2
            and getattr(design, "matrix_max_iterations", None) is None):
        from pixel_metric_lp import solve as metric
        fit = metric(a, b, lam, tol=tol, seconds=80.)
    if fit is None and rho>=.1 and active and retry.get("attempts")==5:
        from dense_pricing import solve as priced_lp
        fit=priced_lp(a,b,lam,tol=tol,seconds=max(320.,seconds))
    if fit is None:
        state={}
        warm=dual=None
        if active and "point" in retry:
            state["point"]=_decode(retry["point"],(2,n,n))
            state["signature"]=retry["graph_signature"]
            state["iterations"]=retry["iterations"]
        elif str(tag[0]) in st.get("anchors",{}):
            anchor=st["anchors"][str(tag[0])]
            if anchor["rho"]>rho:
                old_lam=anchor["rho"]*np.max(abs(a-b))
                pair=_decode(anchor["pair"],(2,n,n))
                prev=envelope_result(a,b,old_lam,*pair,tol,perf_counter(),"verified_previous_penalty")
                if prev is not None:warm,dual=prev.x,prev.metadata["dual"]
        cap=getattr(design,"matrix_max_iterations",None)
        fit=graph(a,b,lam,tol=tol,seconds=seconds,state=state,dtype=np.float32,stride=16,
                  warm=warm,dual_warm=dual,max_iterations=cap)
        if fit is None:
            attempts=retry.get("attempts",0)+1
            if "point" not in state:raise ArithmeticError("Graph LP failed without a resumable iterate")
            if cap is not None and int(state["iterations"])>=cap:
                retries.pop(tag_text,None)
                raise MatrixLimit(dict(fold=tag[0],rho_D=rho,iterations=int(state["iterations"]),cap=cap))
            retries[tag_text]=dict(tag=tag,signature=sig,point=_encode(state["point"]),attempts=attempts,
                                   graph_signature=state["signature"],iterations=int(state["iterations"]))
            return None
    retries.pop(tag_text,None)
    new=envelope_result(a,b,lam,fit.x,fit.metadata["dual"],tol,perf_counter(),
                        fit.metadata.get("numerical_engine","verified_D"))
    if new is None:raise ArithmeticError("Final Dantzig verification failed")
    new.metadata["lambda_value"]=lam
    if .05<rho<=.4:
        st.setdefault("anchors",{})[str(tag[0])]=dict(rho=rho,pair=_encode(np.stack((new.x,new.metadata["dual"]))))
    e["D"][key]=new
    return new


def fit_group(design,job,packed,seconds,methods=None):
    from common import fingerprint
    import methods_ssqda as mod,beta_adapter
    from run_ssqda_screened_v3 import catalogue,best_complete,bound_proof,certify_candidates
    from certify_cv_selections import analyze_cv
    from run_simulation_dantzig import final_diagnostics
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    scenario,rep,family=job
    if methods is None:
        methods=GROUPS[family]
    elif not methods or any(m not in GROUPS[family] for m in methods):
        raise ValueError("Unknown direct method in this covariance family.")
    mod.clear_cache()
    beta_adapter.install(mod)
    from beta_path import install as install_ranged_beta
    install_ranged_beta(mod)
    x,y,folds,meta=design.training_case(scenario,rep)
    opts,cfg=_settings(mod);seed=meta["solver_seed"]
    blank=_blank(job,meta,cfg)
    st=json.loads(zlib.decompress(packed)) if packed else blank
    if st["signature"]!=blank["signature"]:raise ValueError("Checkpoint protocol does not match")
    start=perf_counter()
    def checkpoint():
        st["elapsed"]+=perf_counter()-start
        return None,zlib.compress(engine.json_text(st).encode(),1)
    states={m:catalogue(m,cfg) for m in methods}
    eligible=lambda m:[c for c in states[m] if c.candidate_id not in st["invalid"].get(m,{})]
    for m in methods:
        for c in states[m]:
            for f,nerr in st["folds"].get(m,{}).get(c.candidate_id,[]):
                if f in c.rows or f not in range(5) or not 0<=nerr<=80:raise ValueError("Invalid validation record")
                c.rows[f]=dict(method=m,candidate_id=c.candidate_id,fold=f,status="ok",mistakes=nerr)
    splits=[(x[tr],y[tr],x[va],y[va]) for tr,va in folds]
    # Some folds can admit an exact original-scale separation proof. A solver
    # timeout alone is never evidence that a candidate is inadmissible.
    if design.P == 100:
        _full_rank(job,st,states,splits,cfg,mod)
    else:
        apply_proof(job,st,states,splits,cfg,mod)
        apply_beta(job,st,states,splits,cfg,mod)
    missing_beta=st.setdefault("numerical_beta",{})
    repair_singular_beta = getattr(design, "repair_singular_beta", design.P == 400)
    if repair_singular_beta:
        from correlated400.beta_certificates import repair as certify_missing_beta
        certify_missing_beta(st,states,splits,cfg,mod)
    def beta_key(method,candidate,fold):
        return f"{method}|{candidate.rho_b:g}|{fold}"
    available_only=getattr(design,"select_among_fitted",False)

    def matrix_status(entry,rho,tag):
        try:
            return bounded_d(entry,family,rho,tag,st,seconds,design)
        except (np.linalg.LinAlgError,FloatingPointError):
            if not available_only:raise
            return "matrix_numerical_failure"
        except ArithmeticError as exc:
            if not available_only or str(exc) not in ("Final Dantzig verification failed",
                                                       "Graph LP failed without a resumable iterate"):
                raise
            return "matrix_numerical_failure"

    def fit_candidate(xf,yf,method,stage_seed,candidate):
        try:
            row,=mod.fit_path(xf,yf,method,stage_seed,config=opts,selected_id=candidate.candidate_id)
            return row
        except (np.linalg.LinAlgError,FloatingPointError):
            if not available_only:raise
            return dict(status="numerical_fit_failure",params=candidate.params)

    def exclude(method,candidate,fold,reason):
        st["invalid"].setdefault(method,{})[candidate.candidate_id]=[fold,reason]

    while True:
        for ir,rho in enumerate(cfg["rho_D"]):
            def prior_attempts(fold):
                key=f"{fold}/{ir}"
                retry=st.get("retries",{}).get(key,{})
                if st.get("retry",{}).get("tag")==[fold,ir]:retry=st["retry"]
                return retry.get("attempts",0),fold
            # Other folds can certify the observed-error lower bound before
            # a slow matrix needs further LP iterations on the same fold.
            for f in sorted(range(len(splits)),key=prior_attempts):
                xf,yf,xv,yv=splits[f]
                todo=[]
                for m in methods:
                    best=best_complete(eligible(m),5)
                    todo.extend((m,c) for c in eligible(m) if c.rho_d==rho and f not in c.rows
                                and beta_key(m,c,f) not in missing_beta and not bound_proof(c,best,5))
                if not todo:continue
                e=mod._entry(xf,yf,cfg)
                status=matrix_status(e,rho,[f,ir])
                if status=="resume":return checkpoint()
                if available_only and status!="ok":
                    for m in methods:
                        for c in eligible(m):
                            if c.rho_d==rho and f not in c.rows:
                                exclude(m,c,f,"D_"+status)
                    continue
                if status=="limit":continue
                for m,c in todo:
                    row=fit_candidate(xf,yf,m,(seed+1009*f)%(2**32-1),c)
                    if c.params!=row["params"]:raise ValueError("Changed grid")
                    if available_only and row["status"]!="ok":
                        exclude(m,c,f,row["status"])
                        continue
                    if row["status"].startswith("beta_") and row["status"]!="ok":
                        missing_beta[beta_key(m,c,f)]=row["status"]
                        continue
                    if row["status"]!="ok":raise ArithmeticError((job,f,c.candidate_id,row["status"]))
                    pred=row["model"].predict(xv)
                    if pred.shape!=yv.shape or not np.isin(pred,[0,1]).all():raise ValueError("Invalid validation prediction")
                    nerr=int(np.count_nonzero(pred!=yv))
                    c.rows[f]=dict(method=m,candidate_id=c.candidate_id,fold=f,status="ok",mistakes=nerr)
                    st["folds"].setdefault(m,{}).setdefault(c.candidate_id,[]).append([f,nerr])
                if perf_counter()-start>=seconds:return checkpoint()
        valid={m:eligible(m) for m in methods}
        exhausted={m for m in methods if available_only and not valid[m]}
        selectable={m:vv for m,vv in valid.items() if m not in exhausted}
        cert=certify_candidates(selectable,5)
        order={m:[c.candidate_id for c in vv] for m,vv in selectable.items()}
        rows=[r for vv in selectable.values() for c in vv for r in c.rows.values()]
        check=analyze_cv(rows,order,[80]*5) if order else {"all_selections_certified":True}
        limited_methods={}
        if not cert["all_selections_certified"] or not check["all_selections_certified"]:
            if repair_singular_beta and certify_missing_beta(st,states,splits,cfg,mod):
                continue
            required=[]
            for m in selectable:
                incumbent=best_complete(valid[m],5)
                for c in valid[m]:
                    if c.is_complete(5) or bound_proof(c,incumbent,5):continue
                    required.extend(beta_key(m,c,f) for f in range(5) if f not in c.rows and beta_key(m,c,f) in missing_beta)
            if required:
                attempts=st.setdefault("numerical_beta_retries",{})
                key=min(set(required),key=lambda k:(attempts.get(k,0),k))
                attempts[key]=attempts.get(key,0)+1
                missing_beta.pop(key)
                if attempts[key]<=4:return checkpoint()
            for m in selectable:
                if cert["methods"][m]["selection_certified"] and check["methods"][m]["grid_minimizer_proven"]:
                    continue
                best=best_complete(valid[m],5)
                affected=[]
                for c in valid[m]:
                    if c.is_complete(5) or bound_proof(c,best,5):
                        continue
                    for f in range(5):
                        tag=f"{f}/{cfg['rho_D'].index(c.rho_d)}"
                        if f not in c.rows and tag in st.get("matrix_limits",{}):
                            affected.append(tag)
                if not affected:
                    raise ArithmeticError("Incomplete 42-candidate comparison")
                limited_methods[m]=sorted(set(affected))
        xt,yt=design.test_case(scenario,rep)
        reopened=False
        for m in selectable:
            if m in limited_methods:
                continue
            best=best_complete(valid[m],5);cid=best.candidate_id
            direct=cert["methods"][m]["incumbent"]
            independent=check["methods"][m]["incumbent"]
            if (any(direct[k]!=independent[k] for k in ("candidate_id","total_mistakes","successful_folds")) or
                    direct["candidate_original_index"]!=best.original_index or
                    order[m][independent["candidate_original_index"]]!=cid):
                raise ValueError("Conflicting training selections")
            if m in st["final"] and st["final"][m][0]["selected_candidate"]==cid:continue
            rho=best.rho_d
            e=mod._entry(x,y,cfg)
            tag=[5,cfg["rho_D"].index(rho)]
            status=matrix_status(e,rho,tag)
            if status=="resume":return checkpoint()
            if available_only and status!="ok":
                for c in valid[m]:
                    if c.rho_d==rho:exclude(m,c,5,"D_"+status)
                reopened=True
                break
            if status=="limit":
                limited_methods[m]=["/".join(map(str,tag))]
                continue
            row=fit_candidate(x,y,m,seed,best)
            if available_only and row["status"]!="ok":
                exclude(m,best,5,row["status"])
                reopened=True
                break
            if row["status"]=="beta_lp_status_2" or (repair_singular_beta and row["status"]=="beta_lp_status_1"):
                from weak_d_proof import beta_bounds
                proof=beta_bounds(x,y,e,family).get(LOCATIONS[m])
                if repair_singular_beta and (not proof or not proof["certified"] or
                        proof["lower_radius"]<=best.rho_b*proof["lambda_zero"]+1e-8*max(1.,proof["lambda_zero"])):
                    from correlated400.beta_certificates import lower_radius
                    proof=lower_radius(x,y,e,LOCATIONS[m])
                if (not proof or not proof["certified"] or
                        proof["lower_radius"]<=best.rho_b*proof["lambda_zero"]+1e-8*max(1.,proof["lambda_zero"])):
                    raise ArithmeticError((job,cid,"No refit beta infeasibility proof"))
                for matching in states[m]:
                    if matching.rho_b==best.rho_b:
                        st["invalid"].setdefault(m,{})[matching.candidate_id]=[-1,"beta_infeasible_Farkas"]
                st.setdefault("beta_proofs",[]).append(dict(method=m,fold=-1,rho_beta=[best.rho_b],proof=proof))
                reopened=True;break
            if row["status"]!="ok":raise ArithmeticError((job,cid,row["status"]))
            vals,p,digest=engine.encode_labels(yt,row["model"].predict(xt))
            stats=dict(method=m,status="ok",selected_candidate=cid,selected_params=row["params"],
                       cv_error=best.observed_errors()/400,cv_candidate_count=len(states[m]),
                       cv_invalid_candidates=len(st["invalid"].get(m,{})),
                       cv_infeasible_d_certificates=st.get("D_infeasible",[]),
                       cv_infeasible_beta_certificates=[p for p in st.get("beta_proofs",[]) if p["method"]==m],
                       cv_exclusions=st["invalid"].get(m,{}),cv_protocol=2,
                       cv_observed_mistakes=st["folds"].get(m,{}),
                       cv_bound_pruned_candidates=sum(not c.is_complete(5) for c in valid[m]),
                       cv_selection_certified=True,elapsed_fit_seconds=st["elapsed"]+perf_counter()-start,
                       final_diagnostics=final_diagnostics(row["diagnostics"]),source="new_fit",prediction_sha256=digest,**vals)
            if available_only:
                stats["cv_selection_scope"]="candidates with successful validation and refit"
            st["final"][m]=[stats,base64.b64encode(p).decode()]
        if not reopened:break
    oracle,packed_oracle,_=engine.encode_labels(yt,design.oracle_predict(xt,scenario))
    meta=dict(meta,test_sha256=fingerprint(xt,yt),n_test_per_class=5000,oracle_test_metrics=oracle)
    case=scenario,rep,engine.json_text(meta),np.packbits(yt).tobytes(),packed_oracle
    outputs=[(scenario,rep,m,engine.json_text(row),base64.b64decode(p)) for m,(row,p) in st["final"].items()
             if m not in limited_methods and m not in exhausted]
    for m in exhausted:
        record=dict(method=m,status="solver_unresolved",reason="No grid candidate completed five folds and refitting.")
        outputs.append((scenario,rep,m,engine.json_text(record),None))
    for m,tags in limited_methods.items():
        record=dict(method=m,status="matrix_iteration_limit",limits=[st["matrix_limits"][key] for key in tags])
        outputs.append((scenario,rep,m,engine.json_text(record),None))
    return (case,outputs),None
