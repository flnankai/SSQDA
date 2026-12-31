"""Proximal multiplier solver for the symmetric entrywise Dantzig program.

The sole acceptance criteria refer to the original unrestricted problem.
Covariance equilibration and Newton active sets only precondition the computation.
"""
from time import perf_counter
import numpy as np


def _inner(a, b):
    return float(np.vdot(a, b))


def _soft(a, threshold):
    return np.sign(a) * np.maximum(np.abs(a) - threshold, 0.0)


def _operator(a, first, second):
    v = first @ a @ second
    return 0.5 * (v + v.T)


def certificate(x, y, first, second, penalty):
    target = first - second
    residual = np.abs(_operator(x, first, second) - target).max()
    dual_scale = max(1., np.abs(_operator(y, first, second)).max())
    feasible_y = y / dual_scale
    lower = max(0., -_inner(target, feasible_y) - penalty * np.abs(feasible_y).sum())
    upper = np.abs(x).sum()
    gap = abs(upper - lower) / max(1., upper, lower)
    violation = max(0., residual - penalty)
    ok = violation <= 1.e-8 * max(1., np.abs(target).max()) and gap <= 1.e-6
    return dict(x=x, dual=feasible_y, certified=ok, relative_gap=gap,
                objective=upper, lower=lower, violation=violation, residual=residual)


def reduced_face(first, second, penalty, x, y, fraction=.95, verbose=False):
    """Eliminate strongly active coefficients/constraints, then certify globally."""
    from scipy import linalg, optimize
    import warnings
    n = len(first)
    ii, jj = np.triu_indices(n)
    w = np.where(ii == jj, 1., 2.)
    xv, yv = x[ii, jj], y[ii, jj]
    b = (first - second)[ii, jj]
    r = _operator(x, first, second)[ii, jj] - b
    g = _operator(y, first, second)[ii, jj]
    magnitude = max(1., np.abs(b).max())
    margin_p = max(1.e-6 * magnitude, 8. * max(0., np.abs(r).max() - penalty))
    g = g / max(1., np.abs(g).max())
    nonzero_x = np.abs(xv) > 1.e-7
    # The dual proximal anchor leaves tiny interior multipliers. Constraint
    # proximity also admits rows whose multiplier is legitimately tiny.
    nonzero_y = np.abs(yv) > max(1.e-7, .75 * margin_p / magnitude)
    margin_d = max(.0002, min(.1, 8. * margin_p / magnitude))
    cols = np.flatnonzero(nonzero_x | (np.abs(g) >= 1. - margin_d))
    rows = np.flatnonzero(nonzero_y | (np.abs(r) >= penalty - margin_p))
    size = int(min(np.count_nonzero(nonzero_x), np.count_nonzero(nonzero_y)) * fraction)
    if size == 0:
        return None
    s = np.sort(np.argsort(np.abs(xv))[-size:])
    t = np.sort(np.argsort(np.abs(yv))[-size:])
    cs = np.setdiff1d(cols, s)
    rs = np.setdiff1d(rows, t)
    if max(len(cs), len(rs)) > 950:
        return None

    def block(rows, cols):
        result = np.empty((len(rows), len(cols)), order='F')
        ci, cj = ii[cols], jj[cols]
        for begin in range(0, len(rows), 128):
            ids = rows[begin:begin+128]
            ri, rj = ii[ids, None], jj[ids, None]
            v = first[ri, ci] * second[rj, cj] + second[ri, ci] * first[rj, cj]
            swapped = first[ri, cj] * second[rj, ci] + second[ri, cj] * first[rj, ci]
            result[begin:begin+128] = .5 * (v + swapped * (ci != cj))
        return result

    with warnings.catch_warnings():
        warnings.simplefilter('error', linalg.LinAlgWarning)
        try:
            lu = linalg.lu_factor(block(t, s), overwrite_a=True, check_finite=False)
        except linalg.LinAlgWarning:
            return None
    d, senses = np.sign(xv[s]), np.sign(yv[t])
    h = linalg.lu_solve(lu, b[t] + penalty * senses, check_finite=False)
    cost_base = w[s] * d
    # A core coordinate may turn out to be at zero, or a core row may
    # leave its guessed bound. Add their exact absolute-value epigraphs
    # and bounded slacks on demand, retaining the same dense factorization.
    flips, slacks = np.empty(0, dtype=int), np.empty(0, dtype=int)
    free_cols = np.ones(len(ii), dtype=bool)
    free_rows = np.ones(len(ii), dtype=bool)
    free_cols[s], free_rows[t] = False, False
    solved = {}
    inverse_cols = {}
    epsilon = 3.e-9
    for cycle in range(16):
        need = np.array([c for c in cs if c not in solved], dtype=int)
        if len(need):
            v = linalg.lu_solve(lu, block(t, need), overwrite_b=True, check_finite=False)
            for j, c in enumerate(need):
                solved[c] = v[:,j]
        need = np.array([j for j in slacks if j not in inverse_cols], dtype=int)
        if len(need):
            unit = np.zeros((size, len(need)), order='F')
            unit[need, np.arange(len(need))] = senses[need]
            v = linalg.lu_solve(lu, unit, overwrite_b=True, check_finite=False)
            for j, c in enumerate(need):
                inverse_cols[c] = v[:,j]
        proj = np.column_stack([solved[c] for c in cs]) if len(cs) else np.empty((size,0))
        relax = np.column_stack([inverse_cols[j] for j in slacks]) if len(slacks) else np.empty((size,0))
        base_rows = block(rs, s)
        profiled = block(rs, cs) - base_rows @ proj
        shifted = b[rs] - base_rows @ h
        shift_cost = cost_base @ proj
        mat = np.column_stack((profiled, -profiled, -base_rows @ relax, np.zeros((len(rs),len(flips)))))
        abs_rows = d[flips,None] * proj[flips]
        sign_rows = np.column_stack((abs_rows,-abs_rows,d[flips,None]*relax[flips],-np.eye(len(flips))))
        costs = np.r_[w[cs]-shift_cost, w[cs]+shift_cost,-cost_base @ relax,2*w[s[flips]]]
        bounds = ([(0.,None)]*(2*len(cs)) + [(0.,2*penalty)]*len(slacks) + [(0.,None)]*len(flips))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=optimize.OptimizeWarning)
            result = optimize.linprog(costs, A_ub=np.vstack((mat, -mat, sign_rows)),
                b_ub=np.r_[shifted+penalty,-shifted+penalty,d[flips]*h[flips]],
                bounds=bounds, method='highs', options=dict(threads=1,time_limit=12.,
                    primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9))
        if not result.success:
            if verbose: print('face LP',len(s),len(cs),len(rs),result.message,flush=True)
            return None
        nc, nr = len(cs), len(rs)
        u = result.x[:nc] - result.x[nc:2*nc]
        v = result.x[2*nc:2*nc+len(slacks)]
        duals = result.ineqlin.marginals
        eta1 = duals[nr:2*nr] - duals[:nr]
        effective = cost_base.copy()
        effective[flips] += d[flips] * duals[2*nr:]
        eta0 = linalg.lu_solve(lu, -effective - base_rows.T @ eta1, trans=1, check_finite=False)
        px, dy = np.zeros_like(xv), np.zeros_like(yv)
        px[s], px[cs] = h - proj @ u - relax @ v, u
        dy[t], dy[rs] = eta0 / w[t], eta1 / w[rs]
        primal, dual = np.zeros_like(x), np.zeros_like(y)
        primal[ii,jj] = primal[jj,ii] = px
        dual[ii,jj] = dual[jj,ii] = dy
        check = certificate(primal, dual, first, second, penalty)
        if verbose:
            print('face',cycle,'base',size,'remaining',nc,nr,'flips',len(flips),'slacks',len(slacks),
                  'violation',check['violation'],'gap',check['relative_gap'],flush=True)
        if check['certified']:
            return primal, dual
        gradient = _operator(dual,first,second)[ii,jj]
        residual = _operator(primal,first,second)[ii,jj] - b
        previous = (len(flips),len(slacks),nc,nr)
        flips = np.union1d(flips,np.flatnonzero(d*px[s] < -epsilon))
        slacks = np.union1d(slacks,np.flatnonzero(senses*eta0 < -epsilon))
        cs = np.union1d(cs,np.flatnonzero(free_cols & (np.abs(gradient)>1.+epsilon)))
        rs = np.union1d(rs,np.flatnonzero(free_rows & (np.abs(residual)>penalty+epsilon)))
        if previous == (len(flips),len(slacks),len(cs),len(rs)) or len(cs)+len(flips)+len(slacks)>1100:
            break
    return None


def pdhg_face(first, second, penalty, x0=None, y0=None, max_steps=45000,
              verbose=False, balance=.08, polish=None, seconds=180., linesearch=False):
    """Equilibrate the covariance operator, propose faces, check the original LP."""
    start = perf_counter()
    v = (np.diag(first) * np.diag(second)) ** (-.25)
    # Transform X and Y by the same self-adjoint congruence. In transformed
    # coordinates the weights and box widths change along with the operator.
    scale = np.outer(v, v)
    a, b = first * scale, second * scale
    target = (first - second) * scale
    lam = penalty * scale
    # L' = P L P where P(A)=diag(v) A diag(v).
    x = np.zeros_like(a) if x0 is None else x0 / scale
    y = np.zeros_like(a) if y0 is None else y0 / scale
    lipschitz = np.linalg.eigvalsh(a)[-1] * np.linalg.eigvalsh(b)[-1]
    tau = .99 * balance / lipschitz
    sigma = .99 / (balance * lipschitz)
    wx, wy = tau * scale, sigma * lam
    xb = x.copy()
    if linesearch:
        primal_image = _operator(x,a,b)
        dual_image = _operator(y,a,b)
        step = .99/lipschitz
        attempts = 0
    stages = {200, 600, 1400, 3000, 6000, 10000, 16000, 25000, 40000, 65000, 100000}
    for it in range(1, max_steps+1):
        if linesearch:
            while True:
                attempts += 1
                xn = _soft(x - step*balance*dual_image, step*balance*scale)
                xn_image = _operator(xn,a,b)
                yn = _soft(y + step/balance*(2.*xn_image-primal_image-target),step/balance*lam)
                dx,dy = xn-x,yn-y
                interaction = abs(_inner(xn_image-primal_image,dy))
                ceiling = ((.5/balance*_inner(dx,dx)+.5*balance*_inner(dy,dy))/interaction
                           if interaction>1.e-28 else np.inf)
                accept = step <= ceiling
                step = min((1.-(attempts+1.)**(-.3))*ceiling,
                           (1.+(attempts+1.)**(-.6))*step, 12./lipschitz)
                if accept:
                    break
            x,y,primal_image = xn,yn,xn_image
            dual_image = _operator(y,a,b)
        else:
            y = _soft(y + sigma * (_operator(xb, a, b) - target), wy)
            xn = _soft(x - tau * _operator(y, a, b), wx)
            xb = 2. * xn - x
            x = xn
        if it not in stages and it != max_steps:
            continue
        px, dy = x*scale, y*scale
        result = certificate(px, dy, first, second, penalty)
        if verbose:
            print('pdhg',it,'gap',result['relative_gap'],'viol',result['violation'],
                  'elapsed',perf_counter()-start,flush=True)
        if result['certified'] or perf_counter()-start > seconds:
            break
        if polish is not None:
            polished = polish(px, dy)
            if polished is not None:
                checked = certificate(*polished,first,second,penalty)
                if checked['certified']:
                    result = checked
                    break
    result.update(iterations=it, seconds=perf_counter()-start)
    return result


def solve(first, second, penalty, x0=None, y0=None, seconds=240., verbose=False,
          polish=None, max_outer=80):
    """Return a certified pair if found. Otherwise return explicit diagnostics."""
    start = perf_counter()
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    target = first - second
    a, b = np.diag(first), np.diag(second)
    scale = 1. / np.sqrt(np.maximum(0.5 * (np.outer(a, b) + np.outer(b, a)), 1.e-12))
    rhs = scale * target
    bound = scale * penalty
    x = np.zeros_like(target) if x0 is None else x0 / scale
    y = np.zeros_like(target) if y0 is None else y0 / scale
    sq_scale = scale * scale
    aa, bb, ab = first * first, second * second, first * second

    def op(v):
        return scale * _operator(scale * v, first, second)

    z = np.clip(op(x) - rhs, -bound, bound)
    t = 1.
    krylov_calls = 0
    for outer in range(max_outer):
        anchor = y.copy()
        eta = 1. / t
        wx = t * scale
        for nt in range(40):
            lx = x - t * op(y)
            xn = _soft(lx, wx)
            lz = z + t * y
            zn = np.clip(lz, -bound, bound)
            g = zn + rhs - op(xn) + eta * (y - anchor)
            norm = np.linalg.norm(g)
            if norm < max(1.e-10, 1.e-3 / (outer+1)**1.5):
                break
            in_x = np.abs(lx) > wx
            in_z = np.abs(lz) < bound
            # Jacobi diagonal of t K diag(in_x) K + t diag(in_z) + eta I.
            q = in_x * sq_scale
            v = aa @ q @ bb
            diag = .25 * sq_scale * (v + v.T + 2. * ab @ q @ ab)
            diag = 1. / (t * (diag + in_z) + eta)
            base = t * in_z + eta
            def hessian(direction):
                return t * op(in_x * op(direction)) + base * direction
            r = -g.copy()
            v = diag * r
            d = v.copy()
            rz = _inner(r, v)
            step = np.zeros_like(y)
            cg_tol = max(1.e-11, min(.2, np.sqrt(norm)) * norm)
            for _ in range(180):
                hd = hessian(d)
                alpha = rz / max(_inner(d, hd), 1.e-300)
                step += alpha * d
                r -= alpha * hd
                krylov_calls += 1
                if np.linalg.norm(r) <= cg_tol:
                    break
                v = diag * r
                next_rz = _inner(r, v)
                d = v + (next_rz / rz) * d
                rz = next_rz
            # A directional derivative line search avoids cancellation in the
            # piecewise quadratic dual objective at large penalty parameters.
            direction = op(step)
            slope0 = _inner(g, step)
            if slope0 >= 0.:
                break
            def slope(length):
                at_x = _soft(lx - length * t * direction, wx)
                at_z = np.clip(lz + length * t * step, -bound, bound)
                return (slope0 + _inner(zn - at_z, -step)
                        + _inner(xn - at_x, direction) + length * eta * _inner(step, step))
            if slope(1.) <= .2 * abs(slope0):
                length = 1.
            else:
                lo, hi = 0., 1.
                for _ in range(22):
                    mid = (lo + hi) / 2.
                    sl = slope(mid)
                    if sl > 0.:
                        hi = mid
                    else:
                        lo = mid
                    if abs(sl) < .1 * abs(slope0):
                        break
                length = mid
            y += length * step
            if perf_counter() - start >= seconds:
                break
        x_new = _soft(x - t * op(y), wx)
        z_new = np.clip(z + t * y, -bound, bound)
        x, z = x_new, z_new
        result = certificate(x * scale, y * scale, first, second, penalty)
        if verbose:
            print('outer', outer, 't', t, 'newton', nt, 'cg', krylov_calls, 'residual',
                  result['violation'], 'gap', result['relative_gap'], 'time', perf_counter()-start, flush=True)
        if result['certified'] or perf_counter() - start >= seconds:
            break
        if polish is not None and result['relative_gap'] < .02 and outer % 5 == 0:
            improved = polish(result['x'], result['dual'])
            if improved is not None:
                cand = certificate(*improved, first, second, penalty)
                if cand['certified']:
                    result = cand
                    break
        t = min(1.e4, t * (1.45 if nt <= 15 else 1.05))
    result.update(outer=outer+1, krylov=krylov_calls, seconds=perf_counter()-start)
    return result
