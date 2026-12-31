"""Additional recession tests for difficult DA-QDA holdouts."""
import numpy as np
from scipy import linalg

def _correction(matrix, basis):
    if not basis.rank_ok:
        return float("inf")
    eps = np.finfo(float).eps
    mass = np.sum(abs(matrix)) * (1 + 8 * matrix.size * eps)
    residual = np.sum(abs(basis.F @ matrix)) * (1 + 8 * matrix.size * eps)
    err = (4 * basis.p * eps * basis.fnorm + basis.f_error) * mass
    return basis.rnorm * (residual + err)


def _dual_residual_upper(c, left, right, coordinates):
    """Upper bound for ||C-F0' K F1||_max for an explicit numerical K.

    F0 and F1 span class-specific observation differences. If this upper
    bound is less than the penalty, the loss is coercive and no recession
    direction can exclude the candidate. The search may then go to the
    primal solver. This does not certify any fitted coefficients.
    """
    a=linalg.lstsq(left.F.T,left.basis,check_finite=False)[0]
    b=linalg.lstsq(right.F.T,right.basis,check_finite=False)[0]
    k=(a@coordinates)@b.T
    residual=np.max(np.abs(c-(left.F.T@k)@right.F))
    # Bound subtraction of the [0,1] pixels, covariance formation, and both
    # matrix products. k itself can be treated as the chosen exact dual point.
    eps=np.finfo(float).eps
    mass=np.sum(np.abs(k))*(1+4*k.size*eps)
    allowance=32*eps*(2*len(c)+len(left.F)+len(right.F))*(1+mass)
    return float(residual+allowance)


def projected_bound(c, left, right, target, max_steps=1200):
    """Find a matrix H in the exact Hessian kernel with <C,H> > target ||H||1.

    The smooth dual feasibility distance is minimized on an elementwise box.
    Its projected residual decomposes into left-null columns and right-null
    rows. Both parts are corrected with verified right-inverse error bounds.
    No assumption about convergence or about the numerical rank of C is used.
    """
    if not (left.rank_ok and right.rank_ok):
        return 0.
    u, v = left.basis, right.basis
    # Start slightly inside the box to allow an independently verified
    # strict-dual fit to stop a futile unboundedness search early.
    box=target*.998
    last = extrapolated = np.clip(c, -box, box)
    best = 0.
    eps = np.finfo(float).eps
    for i in range(1, max_steps+1):
        a = c - extrapolated
        u_a = u.T @ a
        coordinates=u_a@v
        projected = (u @ coordinates) @ v.T
        h = a - projected
        z = np.clip(extrapolated + h, -box, box)
        local=i if i<=150 else i-150
        extrapolated = z + ((local-1)/(local+2))*(z-last)
        last = z
        if i==150:
            box=target
            extrapolated=last
        if i % 15:
            continue
        if i<=150 and np.max(abs(c-projected))<target*(1-1e-8):
            if _dual_residual_upper(c,left,right,coordinates)<target:
                return best
        mass = np.sum(abs(h))
        if mass < 1e-11:
            return best
        if np.sum(h*c) <= target*mass:
            continue
        partial = u @ u_a
        h_left, h_right = a - partial, partial - projected
        # h_left has columns orthogonal to the class-0 contrasts and h_right
        # has rows orthogonal to the class-1 contrasts, up to these corrections.
        delta = _correction(h_left, left) + _correction(h_right.T, right)
        delta += 8*eps*(np.sum(abs(a)) + np.sum(abs(partial)) + np.sum(abs(projected)))
        cv_error = 512*eps*len(c)
        max_c = np.max(abs(c)) + cv_error
        roundoff = 8*c.size*eps*mass*max_c
        lower = (np.sum(h*c)-roundoff-delta*max_c)/(mass*(1+8*c.size*eps)+delta)-cv_error
        best = max(best, lower)
        if lower > target:
            return lower
    return best
