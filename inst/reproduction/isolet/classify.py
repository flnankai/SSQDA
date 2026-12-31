"""ISOLET M versus N, four training blocks and the official test set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "simulation"
sys.path[:0] = [str(path) for path in (
    ROOT / "engine", SIM / "real_concrete22", SIM / "moderate100", SIM
)]

import numpy as np
import direct
import isolet_data
from common import CONFIG

METHODS = (
    "SSQDA", "OM--SSCov", "SM--OCov", "SDAR", "SLDA", "DA-QDA", "SQDA",
    "DAP", "SSDA", "Ridge-LDA", "Ridge-QDA", "Random-Forest", "Neural-Net",
    "SVM-RBF", "Logistic", "KNN", "MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA",
    "CODA-LS", "QUADRO",
)
FIXED = ("MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA", "QUADRO")


def fit_path(method, x, y, seed, candidate=None):
    if method in ("OM--SSCov", "SM--OCov", "SDAR", "SLDA"):
        return direct.comparison_path(method, x, y, seed, candidate)
    if method == "DA-QDA":
        import da_qda
        return da_qda.fit_path(method, x, y, seed, candidate)
    if method in ("CODA-LS", "SSDA", "QUADRO"):
        import methods_rank as module
    elif method in ("DAP", "SQDA"):
        import methods_sparse_qda as module
    else:
        import methods_classical as module
    return module.fit_path(x, y, method, seed, config=CONFIG.get("method_options", {}),
                           selected_id=candidate)


def clime_obstruction(x, y):
    """Check the full training sample before attempting the QUADRO fit."""
    from rank_adapter import clime_infeasibility
    p = x.shape[1]
    for label in (0, 1):
        sample = x[y == label]
        radius = np.sqrt(np.log(p) / len(sample))
        constant = np.flatnonzero(np.ptp(sample, axis=0) == 0)
        if len(constant) and radius < 1:
            return (f"Class {label}, constant coordinate {constant[0]+1}, "
                    f"CLIME residual >= 1 > {radius:.6g}")
        cert = clime_infeasibility(sample, max_columns=32)
        if cert is not None:
            return (f"Class {label}, CLIME residual >= "
                    f"{cert['radius_lower_bound']:.6g} > {radius:.6g}")


def score_fold(method, x, y, blocks, fold):
    if method == "SSQDA":
        return direct.refined_fold(fold, x, y, blocks)
    train, scaler = direct.fitting_features(x[blocks != fold])
    valid = np.ascontiguousarray(scaler.transform(x[blocks == fold]))
    labels = y[blocks == fold]
    scores = {}
    for row in fit_path(method, train, y[blocks != fold], direct.SEED + 1009 * fold):
        loss = None
        if row["status"] == "ok":
            pred = row["model"].predict(valid)
            loss = int(np.count_nonzero(pred != labels))
        scores[row["candidate_id"]] = (loss, row["status"])
    return scores


def rank_candidates(folds):
    ids = list(folds[0])
    if any(list(fold) != ids for fold in folds):
        raise RuntimeError("Inconsistent candidate sets across folds")
    cv = {}
    for cid in ids:
        losses, statuses = zip(*(fold[cid] for fold in folds))
        cv[cid] = dict(fold_errors=losses, status=statuses,
                       total=sum(losses) if None not in losses else None)
    # Stable sorting preserves the method's grid order for tied validation losses.
    ranked = sorted((cid for cid in ids if cv[cid]["total"] is not None),
                    key=lambda cid: cv[cid]["total"])
    return ranked, dict(considered=len(ids), eligible=len(ranked), training_cv=cv)


def refit(method, x, y, xt, ranked):
    if method == "SSQDA":
        return direct.refit(x, y, xt, ranked)
    train, scaler = direct.fitting_features(x)
    failed = {}
    if method == "QUADRO":
        reason = clime_obstruction(train, y)
        if reason:
            return None, None, {ranked[0]: reason}
    for cid in ranked:
        try:
            row, = fit_path(method, train, y, direct.SEED, cid)
            if row["status"] != "ok":
                failed[cid] = row["status"]
                continue
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            failed[cid] = str(exc)
            continue
        if row["candidate_id"] != cid:
            raise RuntimeError(f"Unexpected candidate for {method}")
        pred = row["model"].predict(np.ascontiguousarray(scaler.transform(xt)))
        return cid, pred, failed
    return None, None, failed


def evaluate(task):
    method, x, y, xt, blocks = task
    if method in FIXED:
        ranked = ["lambda1_1_r_2" if method == "QUADRO" else "fixed"]
        report = {}
    else:
        folds = []
        for fold in range(4):
            try:
                folds.append(score_fold(method, x, y, blocks, fold))
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                return dict(status="fold_failed", fold=fold+1, reason=str(exc)), None
        ranked, report = rank_candidates(folds)
        if not ranked:
            return dict(report, status="no_eligible_candidate"), None
    selected, pred, failures = refit(method, x, y, xt, ranked)
    report["full_training_failures"] = failures
    if pred is None:
        return dict(report, status="no_full_fit"), None
    if pred.shape != (len(xt),) or not np.isin(pred, [0, 1]).all():
        raise ValueError(f"Invalid predictions for {method}")
    if "training_cv" in report:
        report["cv_errors"] = report["training_cv"][selected]["total"]
    return dict(report, status="ok", selected=selected), pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    x, y, xt, yt, folds = isolet_data.load()
    n0, n1 = map(int, np.bincount(yt))
    blocks = np.empty(len(y), dtype=int)
    for i, (_, valid) in enumerate(folds):
        blocks[valid] = i

    results = {}
    tasks = [(method, x, y, xt, blocks) for method in METHODS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for method, (report, pred) in zip(METHODS, pool.map(evaluate, tasks)):
            if pred is not None:
                fp = int(np.count_nonzero((yt == 0) & (pred == 1)))
                fn = int(np.count_nonzero((yt == 1) & (pred == 0)))
                report.update(direct.metrics(fp, fn, n0, n1))
            results[method] = report
            print(method, report["status"], report.get("selected", ""), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    details = args.output / "isolet_classification.json"
    details.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    with (args.output / "isolet_classification.csv").open("w", encoding="utf-8", newline="") as f:
        names = ["method", "error", "specificity", "sensitivity", "mcc"]
        writer = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for method, entry in results.items():
            if entry["status"] == "ok":
                writer.writerow(dict(entry, method=method))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
