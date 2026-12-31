"""Restricted equality-constrained QUADRO QPs, checked against all original coordinates."""
from time import perf_counter

import numpy as np
from scipy import linalg

from correlated_t3.quadro_recovery import PackedObjective


def spectral_positive_part(matrix):
    """Same symmetric cone projection using divide-and-conquer for these 200x200 matrices."""
    values, vectors = linalg.eigh(matrix, driver="evd", lower=True, check_finite=False)
    negative = values < 0.
    vectors = vectors[:, negative]
    lower = np.tril(matrix, -1)
    symmetric = lower + lower.T
    np.fill_diagonal(symmetric, np.diag(matrix))
    return symmetric - (vectors*values[negative]) @ vectors.T


def _face(h, a, c, support, signs):
    """Solve the equality-constrained quadratic on the proposed nonzero signs."""
    if not len(support):
        return None
    block = h[np.ix_(support, support)]
    v = a[support]
    try:
        factor = linalg.cho_factor(block, check_finite=False)
        unconstrained, axis = linalg.cho_solve(
            factor, np.column_stack((-c[support]*signs, v)), check_finite=False).T
    except linalg.LinAlgError:
        return None
    denominator = v @ axis
    if denominator <= 0:
        return None
    nu = (v @ unconstrained - 1.) / denominator
    nonzero = unconstrained - nu*axis
    if np.any(nonzero*signs <= 0):
        return None
    x = np.zeros(len(a))
    x[support] = nonzero
    return x, nu


def _restricted(h, primary_a, primary_c, initial, tolerance):
    """Use scaled ADMM iterates to identify signs, then solve and verify the face."""
    scale = np.sqrt(np.maximum(np.diag(h), 1e-18))
    h /= scale[:, None]
    h /= scale[None, :]
    a, c = primary_a/scale, primary_c/scale
    z = scale*initial
    shape = len(z)
    u = np.zeros(shape)
    rho = 1.
    penalty_matrix = h.copy()
    penalty_matrix.flat[::shape+1] += rho
    factor = linalg.cho_factor(penalty_matrix, overwrite_a=True, check_finite=False)
    axis = linalg.cho_solve(factor, a, check_finite=False)
    axis_norm = a @ axis
    if axis_norm <= 0:
        return None
    last = None
    for it in range(701):
        if it % 10 == 0:
            support = np.flatnonzero(z)
            signs = np.sign(z[support])
            face = tuple(((1+support)*signs).astype(int))
            if last != face:
                polished = _face(h, a, c, support, signs)
                if polished is not None:
                    x, nu = polished
                    stationarity = (h @ x + nu*a) * scale
                    violation = np.abs(stationarity) - primary_c
                    violation[support] = np.abs(stationarity[support]+primary_c[support]*signs)
                    if np.max(violation) < tolerance and abs(a@x-1.) <= 1e-9:
                        return x/scale, nu
                last = face
        x = linalg.cho_solve(factor, rho*(z-u), check_finite=False)
        x -= ((a @ x - 1.)/axis_norm)*axis
        relaxed = 1.6*x - .6*z
        shifted = relaxed + u
        z = np.sign(shifted)*np.maximum(np.abs(shifted)-c/rho, 0.)
        u = shifted-z
    return None


def solve(rank, obj, lam1, lam2, initial=None, tol=2e-6):
    start = perf_counter()
    packed = PackedObjective(obj, lam1, lam2)
    if initial is None:
        j = np.argmax(np.abs(packed.a)/packed.cost)
        z = np.zeros_like(packed.a)
        z[j] = 1./packed.a[j]
    else:
        z = packed.pack(initial)
    active = np.flatnonzero(z)
    tol_full = tol*(1.+max(lam1,lam2))
    max_size = 3000
    for round_no in range(30):
        if not 0 < len(active) <= max_size:
            return None
        result = _restricted(packed.hessian(active), packed.a[active], packed.cost[active],
                             z[active], .25*tol_full)
        if result is None:
            return None
        local, nu = result
        z.fill(0.)
        z[active] = local
        full = packed.unpack(z)
        gradient = obj.gradient(full)
        stat = gradient + nu*obj.a
        penalty = np.r_[np.full(obj.p**2,lam1), np.full(obj.p,lam2)]
        kkt = rank._kkt_l1(stat, full, penalty)
        equality = abs(obj.a@full-1.)
        if equality <= 1e-9 and kkt <= tol_full:
            return full, dict(converged=True, iterations=round_no+1, kkt_residual=float(kkt),
                              kkt_tolerance=float(tol_full), equality_residual=float(equality),
                              objective=float(.5*full@gradient+penalty@abs(full)),
                              lipschitz_upper_bound=float(obj.L), seconds=perf_counter()-start,
                              quadratic_nonzeros=int(np.count_nonzero(full[:obj.p**2])),
                              linear_nonzeros=int(np.count_nonzero(full[obj.p**2:])),
                              recovery_engine="restricted_equality_QP_with_full_KKT")
        violations = (abs(packed.pack(stat))-packed.cost)/packed.weights
        violations[active] = -np.inf
        added = np.flatnonzero(violations > .5*tol_full)
        if not len(added):
            return None
        batch = min(384, max(96, len(active)//2))
        if len(added) > batch:
            added = added[np.argpartition(violations[added],-batch)[-batch:]]
        active = np.union1d(np.flatnonzero(z), added)
    return None


def install(rank):
    if getattr(rank, "_p200_quadro_installed", False):
        return
    import fast_methods
    fast_methods._positive_part = spectral_positive_part
    psd_projection = rank._psd_maxnorm_projection
    def project(matrix, tol=2e-7, max_iter=6000):
        # Retain the existing ADMM iterates and first certified stopping point.
        return psd_projection(matrix, tol=tol, max_iter=max(24000, max_iter))
    rank._psd_maxnorm_projection = project
    previous = rank._quadro_solve
    def fit(obj, lam1, lam2, initial=None, max_iter=12000, tol=2e-6):
        if lam1 <= .25:
            try:
                result = solve(rank, obj, lam1, lam2, initial, tol)
            except (ArithmeticError, linalg.LinAlgError):
                result = None
            if result is not None:
                return result
        return previous(obj, lam1, lam2, initial, max_iter, tol)
    rank._quadro_solve = fit
    rank._p200_quadro_installed = True
