"""Safeguarded Anderson extrapolation for the original QUADRO max-norm SDP."""
from collections import deque

import numpy as np
from scipy import linalg
from scipy.linalg.blas import dsyrk

from correlated400 import quadro_projection as ordinary


def _certificate(P, B, U, rho, residual, scale, tol):
    """Return a PSD primal, a feasible dual lower bound, and the original residual."""
    positive = ordinary.symmetrize(P)
    if not np.isfinite(positive).all():
        raise ArithmeticError("Nonfinite primal PSD iterate")
    n = len(B)
    eps = np.finfo(float).eps
    eig, vectors = linalg.eigh(rho * U, lower=True, check_finite=False)
    keep = eig > 0
    gram = vectors[:, keep] * np.sqrt(eig[keep])
    Z = gram @ gram.T
    # Guard cone feasibility against roundoff in the reconstructed matrices.
    # The diagonal increments are included in the measured primal/dual objectives.
    p_guard = 32 * eps * n * max(1., linalg.norm(positive, np.inf))
    z_guard = 32 * eps * n * max(1., linalg.norm(Z, np.inf))
    positive.flat[::n+1] += p_guard
    Z.flat[::n+1] += z_guard
    Z /= max(1., (1. + 8*eps*n*n) * float(abs(Z).sum()))
    products = Z * B
    dual = max(0., -float(products.sum()) - 8*eps*n*n*float(abs(products).sum()))
    primal = float(abs(positive - B).max())
    gap = primal - dual
    residual = residual + p_guard
    if gap < 0 or gap > tol or residual > tol:
        return None
    # Test the actual returned primal and the matrix used for the dual bound.
    linalg.cholesky(positive, lower=True, check_finite=False)
    linalg.cholesky(Z, lower=True, check_finite=False)
    return scale*positive, dict(primal_objective=scale*primal,
                                dual_lower_bound=scale*dual, gap=scale*gap,
                                residual=scale*residual, scale=scale,
                                normalized_gap=gap, normalized_residual=residual)


def accelerated(A, tol=2e-7, max_iter=24000, *, rho=.1):
    native = ordinary._native()
    n = len(A)
    initial_min = float(linalg.eigvalsh(A, subset_by_index=[0,0], check_finite=False)[0])
    if initial_min >= 0:
        return A.copy(), dict(iterations=0, initial_min_eigenvalue=initial_min,
                              primal_objective=0., dual_lower_bound=0., gap=0., residual=0.,
                              solver="already_psd")
    scale = float(max(1., abs(A).max()))
    B = np.asfortranarray(A/scale)
    Y = B.copy(order="F")
    M = Y.copy(order="F")
    U = np.zeros_like(B)
    work = np.empty(n*(n+1)//2)
    threshold = np.zeros(1)
    report = np.zeros(4)
    lower = np.tril_indices(n)
    weights = np.where(lower[0] == lower[1], 1., np.sqrt(2.))
    weighted_state = Y[lower]*weights
    previous_state = previous_displacement = None
    previous_norm = np.inf
    ds, dg = deque(maxlen=8), deque(maxlen=8)
    accepted = 0
    for iteration in range(1,min(max_iter,8000)+1):
        w, vectors = linalg.eigh(M, lower=True, driver="evd", check_finite=False)
        count = np.searchsorted(w,0.)
        P = M.copy(order="F")
        if count:
            v = vectors[:,:count] * np.sqrt(-w[:count])
            P = dsyrk(1.,v,beta=1.,c=P,lower=True,overwrite_c=True)
        check = int(iteration % 10 == 0)
        if not native.step(n,P,B,Y,U,M,work,1/rho,threshold,check,report):
            raise ArithmeticError("Failed l1-ball projection")
        if not check:
            continue
        if report[1] <= tol:
            certified = _certificate(P,B,U,rho,report[1],scale,tol)
            if certified is not None:
                matrix,diagnostics = certified
                diagnostics.update(iterations=iteration, initial_min_eigenvalue=initial_min,
                                   solver="anderson_maxnorm_admm", accelerated_steps=accepted)
                return matrix,diagnostics
        # Periodic Anderson uses the Douglas--Rachford state Y+U. Pack one
        # triangle with Frobenius weights and screen the extrapolated move.
        after = (Y[lower]+U[lower])*weights
        displacement = after-weighted_state
        length = linalg.norm(displacement)
        if previous_displacement is not None and length <= 1.4*previous_norm:
            ds.append(weighted_state-previous_state)
            dg.append(displacement-previous_displacement)
            E = np.column_stack(dg)
            H = E.T@E
            H.flat[::len(ds)+1] += 1.e-11*max(float(np.diag(H).max()), 1.e-30)
            c = linalg.solve(H,E.T@displacement,assume_a="pos",check_finite=False)
            move = (np.column_stack(ds)+E)@c
            if (np.isfinite(move).all() and linalg.norm(move)<=1000*length
                    and linalg.norm(displacement-E@c)<=.97*length):
                after -= move
                P[lower] = after/weights
                U.fill(0.)
                if not native.step(n,P,B,Y,U,M,work,1/rho,threshold,0,report):
                    raise ArithmeticError("Failed extrapolated l1-ball projection")
                accepted += 1
        elif previous_displacement is not None:
            ds.clear()
            dg.clear()
        previous_state,previous_displacement = weighted_state,displacement
        previous_norm,weighted_state = length,after
    raise RuntimeError("Anderson max-norm projection did not pass its certificate")


def project(A, tol=2e-7, max_iter=24000):
    try:
        return accelerated(A,tol,max_iter)
    except (ArithmeticError, linalg.LinAlgError, RuntimeError) as error:
        P,diag = ordinary.project(A,tol,max_iter)
        diag.update(solver="original_maxnorm_admm", anderson_fallback=type(error).__name__)
        return P,diag
