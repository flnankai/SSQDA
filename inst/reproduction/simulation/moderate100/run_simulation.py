"""Shared method registry and stratified cross-validation."""
import time

MODULES = dict(classical="methods_classical", rank="methods_rank", sparse="methods_sparse_qda", ssqda="methods_ssqda")
REGISTRY = {
    "classical": ("Ridge-LDA", "Ridge-QDA", "Random-Forest", "Neural-Net", "SVM-RBF", "Logistic", "KNN",
                  "MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA"),
    "rank": ("CODA-LS", "SSDA", "QUADRO"),
    "sparse": ("DA-QDA", "SQDA", "DAP"),
    "ssqda": ("SSQDA-Huber", "SDAR", "SLDA", "SM--OCov", "OM--SSCov"),
}
METHODS = sum(REGISTRY.values(), ())
METRICS = ("error", "specificity", "sensitivity", "mcc")


def fit_standard(module, methods, X, y, folds, seed, cfg):
    import numpy as np
    from common import metrics
    counts = {method:{} for method in methods}
    fixed = set(getattr(module, "FIXED_METHODS", ()))
    elapsed = dict.fromkeys(methods, 0.)
    for fold, (tr, va) in enumerate(folds):
        xf, yf, xv, yv = X[tr], y[tr], X[va], y[va]
        for method in methods:
            if method in fixed:
                continue
            start = time.monotonic()
            path = module.fit_path(xf, yf, method, (seed+1009*fold) % (2**32-1), config=cfg)
            for fit in path:
                count = counts[method].setdefault(fit["candidate_id"], [])
                if fit["status"] == "ok":
                    pred = fit["model"].predict(xv)
                    metrics(yv, pred)
                    count.append(int(np.sum(pred != yv)))
            elapsed[method] += time.monotonic() - start
    output = []
    for method in methods:
        valid = {cid:sum(v) for cid,v in counts[method].items() if len(v)==len(folds)}
        choice = None if method in fixed else min(valid, key=valid.get)
        start = time.monotonic()
        fitted, = module.fit_path(X, y, method, seed, config=cfg, selected_id=choice)
        if fitted["status"] != "ok":
            raise RuntimeError((method, choice, fitted["status"]))
        row = dict(method=method, status="ok", selected_candidate=fitted["candidate_id"], selected_params=fitted["params"],
                   cv_error=None if choice is None else valid[choice]/len(y), cv_candidate_count=len(counts[method]),
                   cv_invalid_candidates=len(counts[method])-len(valid), cv_bound_pruned_candidates=0,
                   cv_selection_certified=None, elapsed_fit_seconds=elapsed[method]+time.monotonic()-start)
        output.append((row, fitted["model"]))
    return output
