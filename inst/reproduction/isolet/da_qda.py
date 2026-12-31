"""Time-budgeted CPU evaluation of the archived DA-QDA candidates."""
from time import monotonic
from unittest.mock import patch

import numpy as np


PATH_SECONDS = 54.
D_TOL = 1e-3
LINEAR_TOL = 1e-4


def fit_path(method, X, y, seed, selected=None):
    from common import CONFIG
    import da_adapter as active
    import methods_sparse_qda as sparse

    if method != "DA-QDA":
        raise ValueError(method)
    end = monotonic() + PATH_SECONDS
    restricted_solve = active._restricted_solve

    def bounded_fit(solve, seconds, *args, **kwargs):
        if monotonic() >= end:
            return None, dict(converged=False, reason="fold_time_budget")
        due = min(end, monotonic() + seconds)

        def restricted(h, *inner):
            if monotonic() >= due:
                raise TimeoutError("active_set_time_budget")
            # This limits the largest dense Cholesky operation between clock checks.
            if h.shape[0] > 2700:
                raise TimeoutError("active_set_dense_block_limit")
            return restricted_solve(h, *inner)

        try:
            with patch.object(active, "_restricted_solve", restricted):
                return solve(*args, **kwargs)
        except TimeoutError as exc:
            return None, dict(converged=False, reason=str(exc))

    class CpuDTrace(active.ActiveDTrace):
        def solve(self, penalty):
            budget = 13. if penalty >= .36 * np.abs(self.C).max() else 9.
            return bounded_fit(super().solve, budget, penalty)

    def linear(s, gamma, penalty, initial=None, tol=LINEAR_TOL, maxiter=60):
        return bounded_fit(active.solve_linear, 2., s, gamma, penalty, initial=initial,
                           tol=tol, maxiter=maxiter)

    # Original ratio lists, warm-start order, intercept, and prediction rule.
    options = dict(CONFIG.get("method_options", {}), da_d_tol=D_TOL,
                   da_linear_tol=LINEAR_TOL, da_d_maxiter=42, da_linear_maxiter=60)
    with patch.object(sparse, "DTraceADMM", CpuDTrace), patch.object(sparse, "solve_quadratic_lasso", linear):
        return sparse.fit_path(X, y, method, seed, config=options, selected_id=selected)
