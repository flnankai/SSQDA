"""Certified CLIME constraint generation and exact PSD projections for ZIP QUADRO."""

import warnings

import numpy as np
from scipy import linalg, optimize


def _column_lp(S, target, lam, rows, columns):
    """Use the source LP's split variables, objective, solver and tolerances."""
    sub = S[np.ix_(rows, columns)]
    signed = np.concatenate((sub, -sub), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optimize.OptimizeWarning)
        return optimize.linprog(
            np.ones(2 * len(columns)),
            A_ub=np.vstack((signed, -signed)),
            b_ub=np.r_[target[rows] + lam, -target[rows] + lam],
            bounds=(0, None),
            method="highs-ds",
            options={"threads": 1, "primal_feasibility_tolerance": 1e-8,
                     "dual_feasibility_tolerance": 1e-8},
        )


def _certified_unique(S, target, lam, coef, dual):
    """Use full-space primal/dual feasibility, zero gap and a sufficient rank test."""
    tolerance = 3e-10
    if np.max(np.abs(S @ coef - target)) > lam + tolerance:
        return False
    correlation = np.abs(S.T @ dual)
    if correlation.max() > 1 + tolerance:
        return False
    objective = np.abs(coef).sum()
    lower_bound = target @ dual - lam * np.abs(dual).sum()
    if abs(objective - lower_bound) > tolerance * max(1., objective):
        return False
    # By complementary slackness every optimum is zero outside these columns
    # and has identical fitted values on the rows with nonzero duals.
    possible = np.flatnonzero(correlation >= 1 - 1e-7)
    fixed = np.flatnonzero(np.abs(dual) > 1e-8)
    if len(possible) == 0 or len(possible) > len(fixed):
        return False
    singular = np.linalg.svd(S[np.ix_(fixed, possible)], compute_uv=False)
    return singular[-1] > 1e-8 * max(1., singular[0])


def _clime_column(S, target, j, lam, all_indices):
    coef = np.zeros_like(target)
    dual = np.zeros_like(target)
    if S[j, j] > 0 and 0 < lam < 1:
        coef[j] = (1 - lam) / S[j, j]
        dual[j] = 1 / S[j, j]
        if _certified_unique(S, target, lam, coef, dual):
            return coef, 0, "diagonal"
        # Include the violated constraints and improving variables from this
        # feasible one-coordinate subproblem. Retain them at later iterations.
        rows = np.union1d(j, np.flatnonzero(np.abs(S @ coef - target) > lam - 1e-9))
        cols = np.union1d(rows, np.flatnonzero(np.abs(S.T @ dual) >= 1 - 1e-9))
        iterations = 0
        for _ in range(6):
            result = _column_lp(S, target, lam, rows, cols)
            if not result.success:
                break
            iterations += int(result.nit)
            coef.fill(0.)
            dual.fill(0.)
            coef[cols] = result.x[:len(cols)] - result.x[len(cols):]
            halves = result.ineqlin.marginals
            dual[rows] = halves[:len(rows)] - halves[len(rows):]
            if _certified_unique(S, target, lam, coef, dual):
                return coef, iterations, "restricted"
            new_rows = np.union1d(rows, np.flatnonzero(np.abs(S @ coef - target) > lam + 1e-10))
            new_cols = np.union1d(cols, np.flatnonzero(np.abs(S.T @ dual) > 1 + 1e-10))
            if len(new_rows) == len(rows) and len(new_cols) == len(cols):
                break
            rows, cols = new_rows, np.union1d(new_cols, new_rows)
    # If uniqueness or accuracy is uncertain, run the original full LP.
    result = _column_lp(S, target, lam, all_indices, all_indices)
    if not result.success:
        raise RuntimeError("CLIME column LP failed: " + result.message)
    return result.x[:len(target)] - result.x[len(target):], int(result.nit), "full"


def clime_precision(S, lam):
    p = len(S)
    all_indices = np.arange(p)
    precision = np.empty_like(S, dtype=float)
    max_violation = 0.
    iterations = 0
    counts = dict(diagonal=0, restricted=0, full=0)
    for j in range(p):
        target = np.zeros(p)
        target[j] = 1.
        column, nit, route = _clime_column(S, target, j, lam, all_indices)
        precision[:, j] = column
        max_violation = max(max_violation, np.max(np.abs(S @ column - target)) - lam)
        iterations += nit
        counts[route] += 1
    # Same componentwise CLIME symmetrization and final check as the ZIP.
    precision = np.where(np.abs(precision) <= np.abs(precision.T), precision, precision.T)
    precision = (precision + precision.T) / 2
    if max_violation > 2e-7:
        raise RuntimeError("CLIME primal feasibility check failed")
    return precision, dict(lambda_value=float(lam), max_column_constraint_violation=float(max_violation),
                           columns=p, lp_iterations=iterations, certified_column_routes=counts)


def _positive_part(matrix):
    """The lower-triangle symmetric matrix minus its negative eigenspace."""
    eigenvalues, vectors = linalg.eigh(matrix, subset_by_value=(-np.inf, 0.),
                                      check_finite=False)
    lower = np.tril(matrix, -1)
    symmetric = lower + lower.T
    np.fill_diagonal(symmetric, np.diag(matrix))
    return symmetric - (vectors * eigenvalues) @ vectors.T


def psd_maxnorm_projection(A, tol=2e-7, max_iter=6000):
    """ZIP consensus ADMM and stopping criteria with a partial-spectrum primal update."""
    from methods_rank import _project_l1_ball

    initial_min = float(linalg.eigvalsh(A, check_finite=False)[0])
    if initial_min >= 0:
        return A.copy(), dict(iterations=0, initial_min_eigenvalue=initial_min,
                              primal_objective=0., dual_lower_bound=0., gap=0., residual=0.)
    scale = float(max(1., np.max(np.abs(A))))
    B = A / scale
    Y = B.copy()
    U = np.zeros_like(B)
    rho = 2.
    for iteration in range(1, max_iter + 1):
        P = _positive_part(Y - U)
        R = P + U - B
        Yold = Y
        Y = B + R - _project_l1_ball(R, 1 / rho)
        U += P - Y
        if iteration % 10:
            continue
        primal = float(np.max(np.abs(P - B)))
        eigz, Vz = linalg.eigh(rho * U, check_finite=False)
        Z = (Vz * np.maximum(eigz, 0.)) @ Vz.T
        Z /= max(1., float(np.sum(np.abs(Z))))
        dual = max(0., -float(np.sum(Z * B)))
        gap = max(0., primal - dual)
        residual = float(np.max(np.abs(P - Y)))
        if gap <= tol and residual <= tol:
            break
        rp = np.linalg.norm(P - Y)
        rd = rho * np.linalg.norm(Y - Yold)
        if rp > 10 * rd and rho < 1e5:
            rho *= 2
            U /= 2
        elif rd > 10 * rp and rho > 1e-5:
            rho /= 2
            U *= 2
    else:
        raise RuntimeError("Max-norm PSD projection did not meet its primal-dual gap tolerance")
    P = (P + P.T) / 2
    return scale * P, dict(iterations=iteration, initial_min_eigenvalue=initial_min,
                           primal_objective=scale * primal, dual_lower_bound=scale * dual,
                           gap=scale * gap, residual=scale * residual)


def install():
    """Install in the current worker only; tuning, fit and prediction code stay original."""
    import methods_rank
    methods_rank._clime_precision = clime_precision
    methods_rank._psd_maxnorm_projection = psd_maxnorm_projection
