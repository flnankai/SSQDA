"""Determine whether the observed folds establish a grid minimizer."""
from __future__ import annotations

import ast

import json
import math
from numbers import Integral
from pathlib import Path

ROOT = Path(__file__).resolve().parent

RULE = "(known_successful_fold_mistakes, original_candidate_index) > (incumbent_total_mistakes, incumbent_index)"

def load_config(config=None):
    return json.loads((ROOT / "config.json").read_text()) if config is None else config


def declared_candidate_orders(config=None, method_names=None):
    """Recover the original order from frozen literal defaults, not log order."""
    config = load_config(config)
    names = {"METHODS", "DEFAULT_D_RATIOS", "DEFAULT_BETA_RATIOS"}
    values = {}
    tree = ast.parse((ROOT / "methods_ssqda.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != names:
        raise ValueError("Cannot recover the frozen SSQDA candidate declaration")
    method_names = list(values["METHODS"] if method_names is None else method_names)
    if len(set(method_names)) != len(method_names) or any(m not in values["METHODS"] for m in method_names):
        raise ValueError("Unknown or duplicated SSQDA method")
    options = dict(config.get("method_options", {}))
    options.update(options.get("ssqda", {}))
    rd = tuple(float(v) for v in options.get("rho_D", values["DEFAULT_D_RATIOS"]))
    rb = tuple(float(v) for v in options.get("rho_beta", values["DEFAULT_BETA_RATIOS"]))
    for grid in (rd, rb):
        if not grid or grid[0] != 1. or grid != tuple(sorted(set(grid), reverse=True)) or any(not 0 < v <= 1 for v in grid):
            raise ValueError("Candidate ratios disagree with the declared decreasing grid")
    number = lambda value: format(float(value), ".8g")
    return {method: (["b" + number(b) for b in rb] if method == "SLDA" else
            ["d" + number(d) + "_b" + number(b) for d in rd for b in rb]) for method in method_names}


def fold_sizes_for_config(config=None):
    config = load_config(config)
    n = 2 * int(config["n_train_per_class"])
    k = int(config["folds"])
    if k < 2 or int(config["n_train_per_class"]) < k:
        raise ValueError("Invalid declared stratified CV sample size")
    # StratifiedKFold assigns the sorted labels round-robin to its fold counts;
    # shuffling changes membership, not these total validation-set sizes.
    return [n // k + int(fold < n % k) for fold in range(k)]


def analyze_cv(records, candidate_orders, fold_sizes):
    """Check CV evidence and prove grid minimizers, without a final-fit claim.

    Missing candidate/fold rows are unknown.  Duplicated rows, unknown IDs,
    noninteger successful losses, and losses outside the fold size are errors.
    Even a failed row containing a numerical mistakes value is NOT evidence.
    """
    sizes = list(fold_sizes)
    if not sizes or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in sizes):
        raise ValueError("Positive integer validation-fold sizes are required")
    k = len(sizes)
    orders = {method: list(order) for method, order in candidate_orders.items()}
    if not orders:
        raise ValueError("No declared methods")
    for method, order in orders.items():
        if not order or len(set(order)) != len(order):
            raise ValueError("Empty or duplicated candidate declaration for " + method)
    lookup = {method: {cid: {} for cid in order} for method, order in orders.items()}
    path_failures = {}
    ordinary_blocks = set()
    successful_records = pruned_records = other_unsuccessful_records = 0
    for record in records:
        method, cid, fold = record.get("method"), record.get("candidate_id"), record.get("fold")
        if method not in orders:
            raise ValueError("Undeclared method in CV evidence: " + str(method))
        if isinstance(fold, bool) or not isinstance(fold, Integral) or not 0 <= fold < k:
            raise ValueError("Invalid CV fold index")
        fold = int(fold)
        status = record.get("status")
        if not isinstance(status, str):
            raise ValueError("Every CV record needs an explicit status")
        if cid == "PATH_FAILURE":
            key = (method, fold)
            if status == "ok" or key in path_failures:
                raise ValueError("Invalid or duplicate whole-path failure")
            path_failures[key] = status
            other_unsuccessful_records += 1
            continue
        if cid not in lookup[method]:
            raise ValueError("Candidate is not in the complete declared grid: " + str(cid))
        if fold in lookup[method][cid]:
            raise ValueError(f"Duplicate candidate/fold evidence: {method}, {cid}, {fold}")
        ordinary_blocks.add((method, fold))
        if status == "ok":
            mistakes = record.get("mistakes")
            if isinstance(mistakes, bool) or not isinstance(mistakes, Integral) or not 0 <= mistakes <= sizes[fold]:
                raise ValueError("Successful-fold mistakes must be an integer within its validation size")
            successful_records += 1
        elif status == "cv_bound_pruned":
            pruned_records += 1
        else:
            other_unsuccessful_records += 1
        lookup[method][cid][fold] = record
    if ordinary_blocks.intersection(path_failures):
        raise ValueError("A whole-path failure overlaps ordinary candidate rows")

    reports = {}
    repair_records = []
    for method, order in orders.items():
        bounds = []
        for index, cid in enumerate(order):
            observed, unknown, lower = [], [], 0
            for fold in range(k):
                record = lookup[method][cid].get(fold)
                if record is not None and record["status"] == "ok":
                    observed.append(fold)
                    lower += int(record["mistakes"])
                else:
                    status = (record["status"] if record is not None else
                              "PATH_FAILURE" if (method, fold) in path_failures else "missing_record")
                    item = dict(fold=fold, status=status)
                    if status == "PATH_FAILURE":
                        item["path_failure_status"] = path_failures[(method, fold)]
                    if record is not None and record.get("mistakes") is not None:
                        item["unvalidated_mistakes_ignored"] = True
                    unknown.append(item)
            bounds.append(dict(candidate_id=cid, candidate_original_index=index,
                observed_successful_folds=observed, observed_mistakes_lower_bound=lower,
                unknown_folds=unknown, fully_evaluated=not unknown,
                no_unknown_error_imputation=True))
        full = [bound for bound in bounds if bound["fully_evaluated"]]
        winner = min(full, key=lambda b: (b["observed_mistakes_lower_bound"], b["candidate_original_index"])) if full else None
        incumbent = (dict(candidate_id=winner["candidate_id"], candidate_original_index=winner["candidate_original_index"],
            total_mistakes=winner["observed_mistakes_lower_bound"], successful_folds=list(range(k))) if winner else None)
        potentially_competitive = []
        for bound in bounds:
            excluded = (not bound["fully_evaluated"] and incumbent is not None and
                (bound["observed_mistakes_lower_bound"], bound["candidate_original_index"]) >
                (incumbent["total_mistakes"], incumbent["candidate_original_index"]))
            bound["excluded_by_bound"] = bool(excluded)
            if bound["fully_evaluated"]:
                bound["comparison"] = "fully_evaluated"
            elif excluded:
                bound["comparison"] = "lexicographic_strictly_worse"
            else:
                bound["comparison"] = "potentially_competitive" if incumbent else "no_complete_incumbent"
                potentially_competitive.append(bound["candidate_id"])
                repair_records.extend(dict(method=method, candidate_id=bound["candidate_id"],
                    candidate_original_index=bound["candidate_original_index"], fold=u["fold"],
                    status=u["status"]) for u in bound["unknown_folds"])
        proven = incumbent is not None and not potentially_competitive
        reports[method] = dict(candidate_order=order, incumbent=incumbent,
            grid_minimizer_proven=proven, candidate_bounds=bounds,
            complete_candidates=len(full), incomplete_candidates=len(bounds)-len(full),
            bound_excluded_incomplete_candidates=sum(b["excluded_by_bound"] for b in bounds),
            potentially_competitive_candidate_ids=potentially_competitive)
    return dict(schema_version=1, scope="CV evidence only; saved selection and final fit checked separately",
        rule=RULE, folds=k, validation_fold_sizes=[int(v) for v in sizes],
        original_grid_order_used=True, unknown_folds_are_not_validated_or_imputed=True,
        supplied_pruning_proofs_trusted=False,
        all_selections_certified=all(report["grid_minimizer_proven"] for report in reports.values()),
        methods=reports, records_requiring_repair=repair_records,
        evidence_counts=dict(successful_records=successful_records,
            explicitly_pruned_records=pruned_records, other_unsuccessful_records=other_unsuccessful_records))
