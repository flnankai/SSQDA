"""Select the fitting paths for a single population, law and dimension."""
import importlib
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import records as engine
import run_simulation as archived
from correlated200 import direct_run

MATRIX_MAX_ITERATIONS = 10000
REPLACEMENT_MATRIX_MAX_ITERATIONS = 100
EXCLUDED = ("MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA")
METHODS = archived.METHODS
DIRECT = {"huber": ("SSQDA-Huber", "OM--SSCov"), "sample": ("SDAR", "SM--OCov")}
BLOCKS = {
    "ssqda": (*DIRECT.values(), ("SLDA",)),
    "rank": (("CODA-LS", "SSDA"), ("QUADRO",)),
    "sparse": (("DA-QDA",), ("SQDA",), ("DAP",)),
    "classical": (("Ridge-LDA", "Ridge-QDA", "KNN", "Logistic", "SVM-RBF"),
                  ("Neural-Net",), ("Random-Forest",), ("MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA")),
}
if sorted(METHODS) != sorted(m for groups in BLOCKS.values() for group in groups for m in group):
    raise RuntimeError("The experiment must include all 22 archive methods exactly once")


def recover_da(module,methods,x,y,folds,seed,options):
    from correlated200.da_path import HybridDTrace,fit_cv
    from correlated400.da_path import LinearSolver
    from correlated400.da_dual import solve

    class BoundedDTrace(HybridDTrace):
        def solve(self,penalty):
            if not self.try_orthant:
                self.maxiter=min(self.maxiter,MATRIX_MAX_ITERATIONS)
                return super().solve(penalty)
            # Solve the same problem in the empirical range on a retry.
            return solve(self.s0,self.s1,self.c,penalty,self.tol,initial=self.z,seconds=240.)

    return fit_cv(module,methods,x,y,folds,seed,options,linear_factory=LinearSolver,
                  quadratic_factory=BoundedDTrace,proof_steps=4000)


def _fit_sq(module, methods, x, y, folds, seed, options):
    try:
        return archived.fit_standard(module, methods, x, y, folds, seed, options)
    except RuntimeError as exc:
        problem = exc.args[0] if exc.args else None
        if not (isinstance(problem, tuple) and len(problem) == 3 and
                problem[0] == "SQDA" and problem[2] == "nonpositive_threshold_covariance"):
            raise
    from admissible_fit import fit
    result = fit(module, methods, x, y, folds, seed, options)
    row, _ = result[0]
    selected, = module.fit_path(x, y, "SQDA", seed, config=options, selected_id=row["selected_candidate"])
    row.update(status="ok", selected_params=selected["params"], inadmissible_refit=problem[1])
    return result


def _fit_qp_grid(module, methods, x, y, folds, seed, options):
    """Check every CV candidate and preserve its original index as the tie breaker."""
    from correlated400.quadro_folds import _fit as quadro_grid
    from common import metrics
    method, = methods
    start = perf_counter()
    def path(xf, yf, stage_seed, selected=None):
        if method == "QUADRO":
            return quadro_grid(module, xf, yf, stage_seed, options, selected)
        extended = dict(options, da_d_maxiter=50000, da_linear_maxiter=100000)
        return module.fit_path(xf, yf, method, stage_seed, config=extended, selected_id=selected)
    ids = None
    losses = {}
    for fold, (tr, va) in enumerate(folds):
        items = path(x[tr], y[tr], (seed+1009*fold) % (2**32-1))
        labels = [item["candidate_id"] for item in items]
        if len(set(labels)) != len(labels) or (ids is not None and ids != labels):
            raise ValueError("Grid order changed across validation folds")
        ids = labels
        for item in items:
            cid = item["candidate_id"]
            if item["status"] != "ok":
                raise ArithmeticError((method, fold, cid, item["status"]))
            pred = np.asarray(item["model"].predict(x[va]))
            metrics(y[va], pred)
            losses[cid] = losses.get(cid, 0) + int(np.count_nonzero(pred != y[va]))
    chosen = min(ids, key=losses.get)
    selected, = path(x, y, seed, chosen)
    if selected["status"] != "ok" or selected["candidate_id"] != chosen:
        raise ArithmeticError((method, "refit", chosen, selected["status"]))
    row = dict(method=method, status="ok", selected_candidate=chosen, selected_params=selected["params"],
               cv_error=losses[chosen]/len(y), cv_candidate_count=len(ids), cv_invalid_candidates=0,
               cv_bound_pruned_candidates=0, cv_selection_certified=True, elapsed_fit_seconds=perf_counter()-start)
    if method == "DA-QDA":
        row["cv_recession_certificates"] = []
    return [(row, selected["model"])]


def _fit_da(module, methods, x, y, folds, seed, options):
    from correlated200.da_path import fit_cv
    try:
        return fit_cv(module, methods, x, y, folds, seed, options)
    except (ArithmeticError, np.linalg.LinAlgError, ValueError):
        # The positive-definite case can also use the longer original ADMM/CD
        # path used for the p=100 t3 recovery. No failed candidate is discarded.
        return _fit_qp_grid(module, methods, x, y, folds, seed, options)


def _ordinary(design, number, scenario, rep, family, methods):
    from common import CONFIG
    module = importlib.import_module(archived.MODULES[family])
    fit = archived.fit_standard
    if number == 1 and design.P == 100 and family == "rank":
        import fast_methods
        from correlated_t3.quadro_recovery import install
        fast_methods.install()
        if methods == ("QUADRO",):
            install(module)
            fit = _fit_qp_grid
    elif family == "rank":
        from rank_adapter import install
        install(module)
        if methods == ("QUADRO",):
            if number == 1 and design.P == 200:
                from correlated200.quadro_path import install as install_quadro
            else:
                from correlated400.quadro_path import install as install_quadro
            from correlated_t3.quadro_recovery import install as install_qp_fallback
            install_quadro(module)
            install_qp_fallback(module)
            fit = _fit_qp_grid
    elif methods == ("SLDA",):
        from run_simulation_dantzig import fit_screened
        if number != 1 or design.P != 100:
            import beta_adapter
            from correlated200.beta_path import install as install_beta
            beta_adapter.install(module)
            install_beta(module)
        if design.P == 400:
            from correlated400.slda import fit
        else:
            fit = fit_screened
    elif methods == ("Random-Forest",):
        from forest_fit import fit_rf as fit
    elif methods == ("DA-QDA",):
        if design.P == 400 and number == 1:
            from correlated400.da_path import fit_cv as fit
        elif design.P == 400:
            fit = recover_da
        elif number != 1 or design.P == 200:
            fit = _fit_da
    elif methods == ("SQDA",):
        fit = _fit_sq
    if hasattr(module, "clear_cache"):
        module.clear_cache()
    x, y, folds, meta = design.training_case(scenario, rep)
    args = (module, methods, x, y, folds, meta["solver_seed"], CONFIG.get("method_options", {}))
    try:
        models = fit(*args)
    except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        if number != 1 or methods not in (("DA-QDA",), ("QUADRO",)):
            raise
        if methods == ("DA-QDA",):
            models = (recover_da if design.P == 400 else _fit_da)(*args)
        else:
            from correlated_t3.quadro_recovery import install as recover_qp
            recover_qp(module)
            models = _fit_qp_grid(*args)
    return _evaluate(design, scenario, rep, meta, models, methods)


def _evaluate(design, scenario, rep, meta, models, methods):
    from common import fingerprint
    xt, yt = design.test_case(scenario, rep)
    metrics, oracle, _ = engine.encode_labels(yt, design.oracle_predict(xt, scenario))
    meta = dict(meta, test_sha256=fingerprint(xt, yt), n_test_per_class=5000, oracle_test_metrics=metrics)
    case = scenario, rep, engine.json_text(meta), np.packbits(yt).tobytes(), oracle
    rows = []
    for row, model in models:
        values, packed, digest = engine.encode_labels(yt, model.predict(xt))
        row = dict(row, **values, source="new_fit", prediction_sha256=digest)
        rows.append((scenario, rep, row["method"], engine.json_text(row), packed))
    if sorted(r[2] for r in rows) != sorted(methods):
        raise ValueError("Missing or duplicate method in a completed job")
    return case, rows


def _recoverable(exc, methods):
    from correlated200.da_path import DASelectionUnresolved
    from correlated400.clime_columns import CLIMEColumnUnresolved
    if isinstance(exc, (FloatingPointError, np.linalg.LinAlgError, DASelectionUnresolved, CLIMEColumnUnresolved)):
        return True
    detail = exc.args[0] if exc.args else None
    if isinstance(detail, tuple) and len(detail) >= 3 and detail[0] in methods:
        return True
    reason = str(exc)
    if reason in ("min() arg is an empty sequence", "No admissible SLDA refit"):
        return True
    return (reason.startswith("No candidate for ") and "admissible" in reason
            or any(item in reason for item in ("No refit beta infeasibility proof",
                    "Incomplete 42-candidate comparison", "d_solver_not_converged", "CLIME column LP failed"))
            or methods == ("QUADRO",) and reason == "QUADRO recovery did not certify the full equality QP")


_NUMERICAL_FAILURES = frozenset({
    "All S starts singular", "No converged S start",
    "Indefinite class scatter in DA-QDA", "CODA Hessian is indefinite after PSD projection",
    "CLIME primal feasibility check failed",
    "Max-norm PSD projection did not meet its primal-dual gap tolerance",
    "Constrained proximal scalar root did not converge",
    "QUADRO moment-separation constraint is infeasible",
    "QUADRO projection variance must be positive",
    "Active QUADRO moment row has zero norm",
})


def _fit(design, number, scenario, rep, family, methods):
    """Use one sequence of fitting draws and fold indices for all classifiers."""
    for covariance, pair in DIRECT.items():
        if all(method in pair for method in methods):
            if number == 2:
                design.matrix_max_iterations = (
                    MATRIX_MAX_ITERATIONS if rep < 100 else REPLACEMENT_MATRIX_MAX_ITERATIONS)
                design.select_among_fitted = rep >= 100
            if number == 1 and design.P == 100:
                # Start with the full-rank LP implementation. An inconclusive
                # selection can be continued with the graph solver below.
                import methods_ssqda
                import fast_dantzig
                from common import CONFIG
                from run_simulation_dantzig import fit_screened
                from correlated_t3.graph_dantzig import solve as graph
                def fallback(a, b, lam, **options):
                    if (not fast_dantzig._sample_low_rho.get()
                            or lam > .0500000001 * float(abs(a - b).max())):
                        return None
                    fit = fast_dantzig.solve_face(a, b, lam, seconds=3., linesearch=True, **options)
                    return fit if fit is not None else graph(a, b, lam, **options)
                fast_dantzig.install(methods_ssqda, fallback=fallback)
                methods_ssqda.clear_cache()
                x, y, folds, meta = design.training_case(scenario, rep)
                try:
                    models = fit_screened(methods_ssqda, methods, x, y, folds,
                                          meta["solver_seed"], CONFIG.get("method_options", {}))
                except (RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                    pass
                else:
                    return _evaluate(design, scenario, rep, meta, models, methods)
            state = None
            while True:
                result, state = direct_run.fit_group(
                    design, (scenario, rep, covariance), state, 120., methods)
                if result is not None:
                    return result
                if state is None:
                    raise RuntimeError("A suspended solver needs a continuation state")
    return _ordinary(design, number, scenario, rep, family, methods)


def draw(design, number, scenario, rep, family, methods):
    """Return one entry per classifier; recover split jobs on the same draw."""
    with threadpool_limits(limits=1):
        try:
            _, rows = _fit(design, number, scenario, rep, family, methods)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if not _recoverable(exc, methods) and str(exc) not in _NUMERICAL_FAILURES:
                raise
            if len(methods) > 1:
                return [row for m in methods for row in
                        draw(design, number, scenario, rep, family, (m,))]
            if number == 1:
                raise
            return [dict(method=methods[0], status="solver_unresolved", reason=str(exc))]
        result = [json.loads(row[3]) for row in rows]
        if sorted(r["method"] for r in result) != sorted(methods):
            raise ValueError("Missing or duplicate method in a completed job")
        return result
