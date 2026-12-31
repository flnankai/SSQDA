"""Verify singular pooled-covariance Dantzig grids, including infeasible penalties."""
from time import perf_counter

import numpy as np


def pooled_lower_bound(x, y):
    from correlated400.da_path import LinearSolver
    solver = LinearSolver(x, y)
    solver._witness()
    if solver.direction is None:
        return 0.
    delta = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
    scale = 2.**np.ceil(np.log2(max(1., np.max(abs(delta)))))
    return float(scale*solver.basis.lower_bound(solver.direction, delta/scale))


def fit(module, methods, x, y, folds, seed, options):
    from beta_path import install
    from run_simulation_dantzig import final_diagnostics
    from run_ssqda_screened_v3 import catalogue
    if tuple(methods) != ("SLDA",):
        raise ValueError(methods)
    start = perf_counter()
    install(module)
    options = dict(options, cache_datasets=6)
    if isinstance(options.get("ssqda"), dict):
        options["ssqda"] = dict(options["ssqda"], cache_datasets=6)
    settings = module._settings(options)
    if settings["slda_covariance"] != "pooled":
        raise ValueError("Unexpected SLDA covariance setting")
    candidates = catalogue("SLDA", settings)
    errors = {c.candidate_id: [] for c in candidates}
    excluded = {}
    def solve(c, xf, yf, f, local_seed, bound):
        if c.rho_b <= .2 and not bound:
            bound.append(pooled_lower_bound(xf, yf))
        delta = xf[yf == 1].mean(axis=0)-xf[yf == 0].mean(axis=0)
        maximum = float(np.max(abs(delta)))
        penalty = c.rho_b*maximum
        if bound and bound[0] > penalty + 1.e-8*max(1., maximum):
            excluded[c.candidate_id] = dict(fold=f, lower=bound[0], penalty=float(penalty))
            return None
        row, = module.fit_path(xf, yf, "SLDA", local_seed, config=options, selected_id=c.candidate_id)
        if row["status"] != "ok":
            raise ArithmeticError(("SLDA", f, c.candidate_id, row["status"], bound))
        return row
    bounds = [[pooled_lower_bound(x[tr], y[tr])] for tr, _ in folds]
    for f, (tr, _) in enumerate(folds):
        group_x, group_y = x[tr], y[tr]
        maximum = float(np.max(abs(group_x[group_y==1].mean(0)-group_x[group_y==0].mean(0))))
        for c in candidates:
            penalty = c.rho_b*maximum
            if bounds[f][0] > penalty + 1.e-8*max(1., maximum):
                excluded.setdefault(c.candidate_id,dict(fold=f, lower=bounds[f][0], penalty=float(penalty)))
    for f, (tr, va) in enumerate(folds):
        xf, yf = x[tr], y[tr]
        bound = bounds[f]
        for c in candidates:
            if c.candidate_id in excluded:
                continue
            row = solve(c, xf, yf, f, (seed+1009*f)%(2**32-1), bound)
            if row is not None:
                pred = row["model"].predict(x[va])
                if pred.shape != y[va].shape or not np.isin(pred, (0,1)).all():
                    raise ArithmeticError("Invalid SLDA validation predictions")
                errors[c.candidate_id].append(int(np.sum(pred != y[va])))
    valid = [c for c in candidates if c.candidate_id not in excluded]
    if not all(len(errors[c.candidate_id])==len(folds) for c in valid):
        raise ArithmeticError("Incomplete SLDA grid")
    bound = []
    for c in sorted(valid, key=lambda c:(sum(errors[c.candidate_id]), c.original_index)):
        row = solve(c, x, y, -1, seed, bound)
        if row is None:
            continue
        record = dict(method="SLDA", status="ok", selected_candidate=c.candidate_id,
                      selected_params=row["params"], cv_error=sum(errors[c.candidate_id])/len(y),
                      cv_candidate_count=len(candidates), cv_invalid_candidates=len(excluded),
                      cv_bound_pruned_candidates=0, cv_selection_certified=True,
                      cv_numerical_failed_candidates=0, cv_observed_mistakes=errors,
                      cv_pooled_infeasibility=excluded, elapsed_fit_seconds=perf_counter()-start,
                      final_diagnostics=final_diagnostics(row["diagnostics"]))
        return [(record, row["model"])]
    raise ArithmeticError("No admissible SLDA refit")
