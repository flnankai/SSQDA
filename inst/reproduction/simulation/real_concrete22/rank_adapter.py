"""Solve the archived QUADRO objective on active coordinates with full KKT checks."""
from time import perf_counter
import warnings

import numpy as np
from scipy import linalg, optimize


def clime_infeasibility(x, penalty=None, max_columns=None):
    """Return a quantitative certificate if the prescribed CLIME LP is infeasible.

    A vector u annihilated by the centered data also annihilates the sample
    covariance. Thus ||S theta-e_j||_infty >= |u_j|/||u||_1 for all theta.
    Correct the fitted null vector on a verified nonsingular column basis and
    conservatively bound the correction to cover floating point roundoff.
    """
    n, p = x.shape
    penalty = np.sqrt(np.log(p) / n) if penalty is None else float(penalty)
    if n > p:
        return None
    differences = x[:-1] - x[-1]
    _, singular, rows = linalg.svd(differences, full_matrices=False,
                                    check_finite=False)
    if singular[-1] < 1e-12 * singular[0]:
        return None
    leverage = np.sum(rows**2, axis=0)
    order = np.argsort(leverage)
    eps = np.finfo(float).eps
    # All entries are differences of bounded features. This entrywise bound
    # covers the initial rounding of those differences, including cancellation.
    input_bound = 3 * eps * max(1., np.max(np.abs(x)))
    def verify(u, j):
        u = u.copy()
        u[j] = 1.
        norm = np.linalg.norm(u, 1) * (1 + 4*p*eps)
        if 1. / norm <= penalty:
            return None
        keep = np.arange(p) != j
        # Correct only coordinates different from j so the numerator stays 1.
        columns = np.where(keep)[0]
        rows_count = n - 1
        _, _, pivot = linalg.qr(differences[:, columns], mode="economic", pivoting=True)
        basis = differences[:, columns[pivot[:rows_count]]]
        inverse = linalg.inv(basis, check_finite=False)
        inv_norm = np.linalg.norm(inverse, 1) * (1 + 4*n*eps)
        basis_norm = np.linalg.norm(basis, 1) * (1 + 4*n*eps)
        residual = np.linalg.norm(np.eye(rows_count) - basis @ inverse, 1)
        residual += 8*n*eps*(1 + basis_norm*inv_norm) + n*input_bound*inv_norm
        if residual >= 1:
            return None
        # ||B_exact^-1||_1 <= ||M||_1/(1-||I-B_exact M||_1).
        inv_bound = inv_norm / (1 - residual)
        raw_residual = np.linalg.norm(differences @ u, 1)
        raw_residual += (8*p*eps*np.linalg.norm(differences, 1) +
                         n*input_bound) * norm
        correction = inv_bound * raw_residual
        lower = (1 - 4*eps) / (norm + correction)
        if lower > penalty:
            return dict(status="certified_infeasible_clime", n=n, p=p,
                        column=int(j), lambda_value=float(penalty),
                        radius_lower_bound=float(lower),
                        correction_l1_upper_bound=float(correction),
                        null_vector=u.tolist())
        return None

    # Search many coordinates together. The affine projection in ADMM
    # satisfies the null-space equations at every iteration to roundoff.
    size = min(p, 32 if max_columns is None else max_columns)
    indices = order[:size]
    sequence = np.arange(size)
    columns = np.eye(p)[:, indices] - rows.T @ rows[:, indices]
    columns /= columns[indices, sequence]
    z, dual = columns.copy(), np.zeros_like(columns)
    for step in range(1, 151):
        previous = z - dual
        affine = previous - rows.T @ (rows @ previous)
        affine += columns * (1 - affine[indices, sequence])
        z = np.sign(affine+dual) * np.maximum(np.abs(affine+dual)-.025, 0.)
        dual += affine - z
        if step % 5 == 0:
            norms = np.abs(affine).sum(axis=0)
            k = int(np.argmin(norms))
            if 1. / norms[k] > penalty + 1e-6:
                out = verify(affine[:, k], indices[k])
                if out is not None:
                    return out

    if max_columns is not None:
        return None
    for j in order[:max_columns]:
        keep = np.arange(p) != j
        a = rows[:, keep]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optimize.OptimizeWarning)
            sol = optimize.linprog(np.ones(2*(p-1)), A_eq=np.c_[a, -a],
                b_eq=rows[:, j], method="highs-ds", options={"threads": 1})
        if not sol.success:
            continue
        u = np.empty(p)
        u[j] = 1.
        u[keep] = sol.x[p-1:] - sol.x[:p-1]
        out = verify(u, j)
        if out is not None:
            return out
    return None


def quadro_infeasibility(x, y, folds):
    """Check required fitting samples, prioritizing the fast multicolumn search."""
    samples = [("cv", i, train) for i, (train, _) in enumerate(folds)]
    samples.append(("refit", -1, np.arange(len(y))))
    for count in (32, None):
        for stage, fold, train in samples:
            for label in (1, 0):
                group = x[train[y[train] == label]]
                certificate = clime_infeasibility(group, max_columns=count)
                if certificate is not None:
                    return dict(certificate, stage=stage, fold=int(fold), label=label)
    return None


def install(rank):
    import fast_methods
    from correlated_mix100.mix_clime import clime_precision
    from correlated_t3.quadro_recovery import PackedObjective, polish

    if getattr(rank, "_concrete_quadro_installed", False):
        return
    fast_methods.install()
    rank._clime_precision = clime_precision
    default_solver = rank._quadro_solve

    def solve(objective, lam1, lam2, initial=None, max_iter=12000, tol=2e-6):
        start = perf_counter()
        # The solution of the linear penalty alone supplies a feasible start
        # with one active coordinate, even when the two classes are ill-scaled.
        if initial is None:
            packed = PackedObjective(objective, lam1, lam2)
            coordinate = np.argmax(np.abs(packed.a) / packed.cost)
            values = np.zeros_like(packed.a)
            values[coordinate] = 1.0 / packed.a[coordinate]
            initial = packed.unpack(values)
        try:
            result, diagnostics = polish(
                rank, objective, lam1, lam2, initial,
                dict(iterations=0, seconds=perf_counter()-start, kkt_residual=None), tol)
            return result, diagnostics
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            return default_solver(objective, lam1, lam2, initial=initial,
                                  max_iter=max_iter, tol=tol)

    rank._quadro_solve = solve
    rank._concrete_quadro_installed = True
