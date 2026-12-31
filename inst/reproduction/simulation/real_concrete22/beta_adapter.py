"""Constraint/column generation for the original vector Dantzig LP."""
from time import perf_counter

import numpy as np
from scipy import linalg


def _largest(values, size):
    eligible = np.flatnonzero(values > 0.)
    if len(eligible) <= size:
        return eligible
    return eligible[np.argpartition(values[eligible], -size)[-size:]]


def _restricted_lp(sigma, delta, lam, rows, cols, time_limit):
    from solver import linprog
    a = sigma[np.ix_(rows, cols)]
    signed = np.c_[a, -a]
    return linprog(np.ones(2*len(cols)), A_ub=np.r_[signed, -signed],
                   b_ub=np.r_[delta[rows]+lam, -delta[rows]+lam],
                   bounds=(0, None), method="highs-ds",
                   options={"time_limit": time_limit, "primal_feasibility_tolerance": 1e-9,
                            "dual_feasibility_tolerance": 1e-9})


def install(module):
    from solver import SolveResult
    if getattr(module, "_pixel_beta_installed", False):
        return
    native = module.solve_beta_lp
    previous = {}

    def solve(sigma, mean_difference, lam, *, time_limit=120.):
        start = perf_counter()
        delta = np.asarray(mean_difference, dtype=float)
        lzero = float(np.max(np.abs(delta)))
        if not 0 <= lam < lzero:
            return native(sigma, delta, lam, time_limit=time_limit)
        sigma = (sigma + sigma.T) * .5
        p = len(delta)
        all_indices = np.arange(p)
        # This key is only a hot start. All checks below use the current
        # matrix and right hand side, even if two data sets share this key.
        key = (p, delta.tobytes(), float(sigma[0, 0]), float(sigma[-1, -1]))
        old_rows, old_cols = previous.get(key, ([], []))
        rows = np.union1d(_largest(np.abs(delta)-lam, 12), old_rows).astype(int)
        cols = np.union1d(rows, old_cols).astype(int)
        iterations = 0
        for step in range(32):
            remaining = time_limit - (perf_counter()-start)
            if remaining <= 0:
                break
            opt = _restricted_lp(sigma, delta, lam, rows, cols, remaining)
            iterations += int(opt.nit or 0)
            if not opt.success:
                if opt.status == 2 and len(cols) < p:
                    cols = all_indices
                    continue
                break
            beta, dual = np.zeros(p), np.zeros(p)
            beta[cols] = opt.x[:len(cols)] - opt.x[len(cols):]
            dual[rows] = (opt.ineqlin.marginals[:len(rows)] -
                          opt.ineqlin.marginals[len(rows):])
            residual = np.abs(sigma @ beta-delta)
            corr = np.abs(sigma.T @ dual)
            rr, scale = float(residual.max()), max(1., float(corr.max()))
            value = float(np.abs(beta).sum())
            lower = max(0., float((delta@dual-lam*np.abs(dual).sum()) / scale))
            gap = max(0., value-lower)/max(1.,value)
            if rr <= lam+2e-9 and scale <= 1.+2e-8 and gap <= 1e-7:
                # Strict complementarity outside these possible columns and
                # independent binding rows identify a unique original optimum.
                possible = np.flatnonzero(corr >= 1.-1e-7)
                binding = np.flatnonzero(np.abs(dual) >= 1e-8)
                if not len(possible) or len(possible) > len(binding):
                    break
                sv = linalg.svdvals(sigma[np.ix_(binding, possible)])
                if sv[-1] <= 1e-9*max(1.,sv[0]):
                    break
                if len(previous) > 40:
                    previous.clear()
                previous[key] = (binding, possible)
                return SolveResult(beta, "optimal_lp", iterations, value, rr,
                    max(0.,rr-lam), lzero, perf_counter()-start, lower, gap,
                    {"dual_max": float(corr.max()/scale), "active_rows": len(rows),
                     "active_columns": len(cols), "certified_unique": True})
            rv, cv = residual-lam-1e-10, corr-1.-1e-9
            rv[rows] = 0.
            cv[cols] = 0.
            new_rows, new_cols = _largest(rv, 16), _largest(cv, 16)
            if not len(new_rows) and not len(new_cols):
                break
            rows = np.union1d(rows, new_rows)
            cols = np.union1d(cols, new_cols)
        return native(sigma, delta, lam, time_limit=time_limit)

    module.solve_beta_lp = solve
    module._pixel_beta_installed = True
