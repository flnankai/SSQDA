"""Training-only path for the quadratic SSQDA fit on ISOLET."""
import math

import numpy as np
from sklearn.preprocessing import StandardScaler
import methods_ssqda as ssqda
from common import CONFIG
import beta_adapter
import budget_direct
import image_solver


D_RATIOS = (0.99, 0.95, 0.90, 0.85, 0.80)
BETA_RATIOS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1)
METHOD = "SSQDA-Huber"
SEED = 20270803
BUDGET_SECONDS = 65
CANDIDATES = [f"d{d:.8g}_b{b:.8g}" for d in D_RATIOS for b in BETA_RATIOS]


DOT_D = (0.99, 0.95, 0.90, 0.85, 0.80, 0.775, 0.75, 0.70)
EXTRA_BETA = (0.85, 0.825, 0.775, 0.75, 0.30, 0.275, 0.25, 0.225, 0.18, 0.16, 0.14, 0.12)
DOT_B = tuple(sorted(set(BETA_RATIOS + EXTRA_BETA), reverse=True))
CIDS = [f"d{d:.8g}_b{b:.8g}" for d in DOT_D for b in DOT_B]


def settings(d_ratios, beta_ratios):
    options = dict(CONFIG.get("method_options", {}))
    # The archived API requires the known zero solution as the warm-start anchor.
    # Only the comparison methods include this anchor in candidate selection.
    ratios = dict(rho_D=(1.0, *d_ratios), rho_beta=beta_ratios)
    options.update(ratios)
    if "ssqda" in options:
        options["ssqda"] = dict(options["ssqda"], **ratios)
    return options


def fitting_features(x):
    if not np.isfinite(x).all():
        raise ValueError("Unexpected nonfinite official ISOLET features")
    # Preserve the original column-major selection, including
    # its floating-point summation order for the training means and variances.
    mask = np.isfinite(x).any(axis=0)
    x = x[:, mask]
    scaler = StandardScaler().fit(x)
    return np.ascontiguousarray(scaler.transform(x)), scaler


def candidates(x, y, ids, seed, consume, options=None):
    """Fit one warm-started path; consume each fit while its cache is resident."""
    if options is None:
        options = settings(DOT_D, DOT_B)
    beta_adapter.install(ssqda)

    def traverse(names, features, labels):
        for cid in ids:
            row, = ssqda.fit_path(features, labels, METHOD, seed, config=options, selected_id=cid)
            if row["candidate_id"] != cid:
                raise RuntimeError("Misaligned archive candidate")
            if consume(row):
                return

    ssqda.clear_cache()
    try:
        budget_direct._run(traverse, (METHOD,), x, y, seconds=BUDGET_SECONDS)
    finally:
        ssqda.clear_cache()
        image_solver.clear()


def is_quadratic(row):
    return row["status"] == "ok" and row["diagnostics"]["D_nnz"] > 0


def score_fold(fold, x, y, blocks, ids, options):
    fit, val = blocks != fold, blocks == fold
    train, scaler = fitting_features(x[fit])
    valid = np.ascontiguousarray(scaler.transform(x[val]))
    target = y[val]
    if np.bincount(target, minlength=2).tolist() != [60, 60]:
        raise ValueError("Unexpected validation block")
    outcome = {}

    def score(row):
        status = row["status"]
        if is_quadratic(row):
            predicted = row["model"].predict(valid)
            outcome[row["candidate_id"]] = (int(np.count_nonzero(predicted != target)), "ok")
        else:
            outcome[row["candidate_id"]] = (None, "D_zero" if status == "ok" else status)

    candidates(train, y[fit], ids, SEED + 1009 * fold, score, options)
    return outcome


def metrics(fp, fn, n0, n1):
    tn, tp = n0-fp, n1-fn
    denominator = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(fp=fp, fn=fn, tn=tn, tp=tp, errors=fp+fn,
                error=(fp+fn)/(n0+n1), specificity=tn/n0, sensitivity=tp/n1,
                mcc=(tp*tn-fp*fn)/denominator if denominator else 0.0)


def refined_fold(fold, x, y, blocks):
    # Preserve the two original paths. The initial 30 fold losses are reused
    # in the expanded grid. Their insertion order does not govern tie breaks.
    scores = score_fold(fold, x, y, blocks, CANDIDATES, settings(D_RATIOS, BETA_RATIOS))
    remaining = [c for c in CIDS if c not in scores]
    scores.update(score_fold(fold, x, y, blocks, remaining, settings(DOT_D, DOT_B)))
    return {c: scores[c] for c in CIDS}


def refit(x, y, xt, ranked):
    train, scaler = fitting_features(x)
    selected, failed = [], {}

    def accept(row):
        if is_quadratic(row):
            selected.append(row)
            return True
        failed[row["candidate_id"]] = row["status"] if row["status"] != "ok" else "D_zero"
        return False

    candidates(train, y, ranked, SEED, accept, settings(DOT_D, DOT_B))
    if not selected:
        return None, None, failed
    row, = selected
    predictions = row["model"].predict(np.ascontiguousarray(scaler.transform(xt)))
    return row["candidate_id"], predictions, failed


def comparison_path(method, x, y, seed, selected):
    """Use the four quadratic and six linear ratios of the comparison rules."""
    options = settings((.8, .6, .4), BETA_RATIOS)
    beta_adapter.install(ssqda)

    def fit(names, features, labels):
        return ssqda.fit_path(features, labels, method, seed, config=options, selected_id=selected)

    ssqda.clear_cache()
    try:
        return budget_direct._run(fit, (method,), x, y, seconds=BUDGET_SECONDS)
    finally:
        ssqda.clear_cache()
        image_solver.clear()
