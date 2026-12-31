"""Solve a symmetric Dantzig LP on the full pixel grid.

An H-metric Douglas–Rachford iteration estimates primal and dual supports.
The resulting LP eliminates a square block of likely positive coefficients
and active residual bounds. Pricing can relax both guesses and add any
original signed variable or constraint. Only the full original-unit primal
and dual check in envelope_result can return a fitted coefficient matrix.
"""

import hashlib
import warnings
from time import perf_counter

import numpy as np
from da_adapter import _active_path_step
from fast_dantzig import _largest, _Master, envelope_result
from pixel_seed_master import _operator
from scipy import linalg
from scipy.optimize._highspy import _core as highs


def _time_left(deadline):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _publish(callback):
    if callback is not None:
        try:
            callback()
        except Exception as exc:
            # An external writer failing is different from a refactorization
            # or malformed numerical warm start. Propagate it to the caller.
            raise RuntimeError("Could not publish numerical LP progress") from exc


def _sparse(vector):
    indices = np.flatnonzero(vector)
    return [indices.tolist(), vector[indices].tolist()]


def _restore_sparse(pair, size):
    ids, values = np.asarray(pair[0], dtype=np.intp), np.asarray(pair[1], dtype=float)
    if (
        ids.ndim != 1
        or ids.shape != values.shape
        or len(ids) > 10000
        or len(ids)
        and (ids.min() < 0 or ids.max() >= size)
        or len(np.unique(ids)) != len(ids)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid sparse numerical warm start")
    result = np.zeros(size)
    result[ids] = values
    return result


class _Hessian:
    """Products and bounded cached submatrices of H in z_ij = w_ij D_ij coordinates."""

    def __init__(self, m, deadline, limit=4200):
        self.deadline = deadline
        self.m = m
        self.limit = min(limit, len(m.i))
        self.indices = np.full(len(m.i), -1, np.int32)
        self.ids = np.empty(0, np.int32)
        self.bank = np.empty((self.limit, self.limit))

    def apply(self, ids, z):
        _time_left(self.deadline)
        m = self.m
        d = np.zeros_like(m.b)
        d[m.i[ids], m.j[ids]] = d[m.j[ids], m.i[ids]] = z / m.weight[ids]
        return _operator(d, m.s1, m.s2)[m.i, m.j]

    def applyfull(self, z):
        ids = np.flatnonzero(z)
        return self.apply(ids, z[ids])

    def block(self, ids):
        _time_left(self.deadline)
        m = self.m
        new = ids[self.indices[ids] < 0]
        n = len(self.ids)
        if len(new) + n > self.limit:
            h = np.empty((len(ids), len(ids)))
            for k in range(0, len(ids), 96):
                h[k : k + 96] = m.block(ids[k : k + 96], ids) / m.weight[ids]
            return h
        if len(new):
            self.ids = np.r_[self.ids, new]
            N = len(self.ids)
            self.indices[new] = np.arange(n, N, dtype=np.int32)
            for j in range(0, len(new), 96):
                rows = new[j : j + 96]
                v = m.block(rows, self.ids) / m.weight[self.ids]
                self.bank[n + j : n + j + len(rows), :N] = v
                self.bank[:N, n + j : n + j + len(rows)] = v.T
        j = self.indices[ids]
        return self.bank[np.ix_(j, j)]


class _Prox:
    """Solve an H-Lasso proximal map and check the KKT residual on every coordinate.

    An inverse anchored on a recent support is corrected by a small Schur
    complement when variables enter or leave. If that update is ill-conditioned
    or changes too many variables, rerun the archived full-KKT active solver.
    """

    def __init__(self, h):
        self.h = h
        self.a = None
        self.P = None
        self.map = None
        self.extra = np.empty(0, np.int32)
        self.pan = None
        self.an = None

    def clear(self):
        self.a = self.P = self.map = self.pan = self.an = None
        self.extra = np.empty(0, np.int32)

    def anchor(self, x):
        self.clear()
        a = np.flatnonzero(x)
        if not 40 <= len(a) <= 3500:
            return
        G = np.asfortranarray(self.h.block(a))
        f = linalg.cho_factor(G, overwrite_a=True, check_finite=False, lower=True)
        P, info = linalg.lapack.dpotri(f[0], lower=1, overwrite_c=1)
        if info:
            return
        ii, jj = np.triu_indices(len(a), 1)
        P[ii, jj] = P[jj, ii]
        self.P = P
        self.a = a
        self.map = np.full(len(x), -1, np.int32)
        self.map[a] = np.arange(len(a))
        self.sign = np.sign(x[a])
        self.an = np.empty((len(a), 0))
        self.pan = self.an

    def block(self, rt, cl):
        h = self.h
        m = h.m
        g = np.empty((len(rt), len(cl)))
        for i in range(0, len(rt), 96):
            g[i : i + 96] = m.block(rt[i : i + 96], cl) / m.weight[cl]
        return g

    def restricted(self, s, ss, rhs, lam):
        _time_left(self.h.deadline)
        a = self.a
        P = self.P
        mp = self.map[s]
        inside = mp >= 0
        ia = mp[inside]
        keep = np.zeros(len(a), bool)
        keep[ia] = True
        delid = np.flatnonzero(~keep)
        cx = s[~inside]
        nd = len(delid)
        nc = len(cx)
        if nd + nc > max(110, 0.34 * len(a)):
            raise ArithmeticError
        sig = self.sign.copy()
        sig[ia] = ss[inside]
        t = P @ (rhs[a] - lam * sig)
        Acy = None
        if nc:
            new = np.setdiff1d(cx, self.extra)
            if len(self.extra) + len(new) > max(350, 0.55 * len(a)):
                raise ArithmeticError
            if len(new):
                ax = self.block(a, new)
                self.an = np.concatenate((self.an, ax), axis=1)
                self.pan = np.concatenate((self.pan, P @ ax), axis=1)
                self.extra = np.r_[self.extra, new]
            sort = np.argsort(self.extra)
            k = sort[np.searchsorted(self.extra[sort], cx)]
            Acy = self.an[:, k]
            R = self.pan[:, k]
            Q = self.block(cx, cx) - Acy.T @ R
            d = rhs[cx] - lam * ss[~inside] - Acy.T @ t
        if nd:
            D = linalg.cho_factor(P[np.ix_(delid, delid)], check_finite=False)
            e = linalg.cho_solve(D, t[delid], check_finite=False)
            if nc:
                Rd = R[delid, :]
                K = linalg.cho_solve(D, Rd, check_finite=False)
                Q += Rd.T @ K
                d += Rd.T @ e
        if nc:
            vals = linalg.cho_solve(
                linalg.cho_factor(Q, check_finite=False), d, check_finite=False
            )
            t -= R @ vals
            if nd:
                e -= K @ vals
        if nd:
            t -= P[:, delid] @ e
        v = np.empty(len(s))
        v[inside] = t[ia]
        if nc:
            v[~inside] = vals
        return v

    def solve(self, rhs, pen, z, tol):
        h = self.h
        vtol = tol * max(1.0, pen, np.max(abs(rhs)))
        s = np.flatnonzero(z)
        ss = np.sign(z[s])
        if self.a is None and len(s):
            try:
                self.anchor(z)
            except linalg.LinAlgError:
                self.clear()
        for it in range(14):
            if self.a is None or not len(s):
                break
            try:
                v = self.restricted(s, ss, rhs, pen)
            except (ArithmeticError, linalg.LinAlgError):
                break
            g = h.apply(s, v) - rhs
            bad = v * ss < 0
            eqerr = abs(g[s] + pen * ss).max(initial=0.0)
            score = abs(g) - pen
            score[s] = -np.inf
            add = np.flatnonzero(score > vtol)
            if not bad.any() and not len(add) and eqerr <= vtol:
                fit = np.zeros_like(z)
                fit[s] = v
                return fit, -it - 1
            if not bad.any() and not len(add):
                break
            if len(add) > 150:
                add = add[np.argpartition(score[add], -150)[-150:]]
            s = np.r_[s[~bad], add]
            ss = np.r_[ss[~bad], -np.sign(g[add])]
        fit, diag = _active_path_step(rhs, h.apply, h.block, z, pen, tol, 220)
        if fit is None:
            raise ArithmeticError("Unverified sparse proximal map")
        try:
            self.anchor(fit)
        except linalg.LinAlgError:
            self.clear()
        return fit, diag["iterations"]


def _propose(master, penalty, state, deadline, warm, dual_warm, progress):
    """Predict a face. Previously proposed coefficients only initialize this iteration."""
    h = _Hessian(master, deadline)
    n = len(master.i)
    tau, sigma, relaxation = 0.14, 1 / 0.14, 1.35
    primal_prox, dual_prox = _Prox(h), _Prox(h)
    if "proposal" in state:
        z = _restore_sparse(state["proposal"][0], n)
        y = _restore_sparse(state["proposal"][1], n)
        completed = int(state.get("iterations", 0))
        if state.get("face_ready"):
            return z, y
    else:
        initial = (
            np.zeros(n) if warm is None else warm[master.i, master.j] * master.weight
        )
        z, _ = _active_path_step(
            master.bvec, h.apply, h.block, initial, penalty * (1 - 2e-5), 1e-7, 400
        )
        if z is None:
            raise ArithmeticError("No full-KKT auxiliary seed")
        hz = h.applyfull(z)
        y = (
            -z / max(1.0, abs(hz).max())
            if dual_warm is None
            else dual_warm[master.i, master.j] * master.weight
        )
        completed = 0
    hz, hy = h.applyfull(z), h.applyfull(y)
    U, V = hz - tau * hy, hy + sigma * hz
    history = []
    previous_state = previous_residual = None
    previous_norm = np.inf
    previous_count = completed
    earliest = max(70, int(state.get("refine_until", 0)))
    latest = max(210, earliest + 60)
    for it in range(completed + 1, max(latest, completed + 5) + 1):
        tol = max(2e-7, 2e-5 / (1 + 0.05 * it))
        z, _ = primal_prox.solve(U, tau, z, tol)
        y, _ = dual_prox.solve(V - sigma * master.bvec, sigma * penalty, y, tol)
        hz, hy = h.applyfull(z), h.applyfull(y)
        state["proposal"] = [_sparse(z), _sparse(y)]
        state["iterations"] = it
        # When a run is resumed the fixed-point state is reconstructed from
        # its sparse proximal pair. Several updates settle the new residual.
        ready = (
            it >= earliest
            and it - previous_count >= 3
            and abs(hz - master.bvec).max() <= 1.006 * penalty
            and abs(hy).max() <= 1.006
        ) or it >= latest
        if ready:
            state["face_ready"] = True
        _publish(progress)
        if ready:
            return z, y
        x2 = 2 * hz - U
        y2 = 2 * hy - V
        dU = 0.5 * (x2 - tau * y2) - hz
        dV = 0.5 * (y2 + sigma * x2) - hy
        point = np.r_[U / np.sqrt(tau), V / np.sqrt(sigma)]
        residual = np.r_[dU / np.sqrt(tau), dV / np.sqrt(sigma)]
        norm = np.linalg.norm(residual)
        if norm > 1.65 * previous_norm:
            history.clear()
        if previous_state is not None:
            history.append((point - previous_state, residual - previous_residual))
        if len(history) > 5:
            history.pop(0)
        step = relaxation * residual
        if len(history) >= 2:
            differences = np.array([r for _, r in history])
            gram = differences @ differences.T
            gram.flat[:: len(gram) + 1] += 1e-6 * max(1e-10, np.trace(gram) / len(gram))
            try:
                weights = linalg.solve(
                    gram, differences @ residual, assume_a="pos", check_finite=False
                )
            except linalg.LinAlgError:
                weights = np.zeros(len(history))
            correction = sum(
                (a * (s + relaxation * r) for a, (s, r) in zip(weights, history)),
                start=np.zeros_like(step),
            )
            if (
                np.linalg.norm(correction) <= 5 * max(norm, 1e-8)
                and abs(weights).sum() <= 9
            ):
                step -= correction
        previous_state, previous_residual, previous_norm = point, residual, norm
        U += np.sqrt(tau) * step[:n]
        V += np.sqrt(sigma) * step[n:]
    raise ArithmeticError("No candidate support")


def _price_face(a, b, m, scale, lam, z, y, state, deadline, tol, started, progress):
    """Eliminate a candidate square face and price the unrestricted LP.

    S indexes signed basic coefficients and T indexes likely binding rows.
    Write their magnitudes as x0 + D v, where v contains generated external
    columns and restored row slacks. Feasibility at v[0]=1 comes from a
    full-domain residual D-trace correction. Its artificial coefficient is
    penalized. The final certificate evaluates the actual original matrices.
    """
    hs = _Hessian(m, deadline, limit=2200)
    n = len(z)
    ii, jj, w = m.i, m.j, m.weight
    coords = np.arange(n)
    if "anchor" in state:
        zr = _restore_sparse(state["anchor"], n)
    else:
        dh = _Prox(hs)
        delta, _ = dh.solve(
            m.bvec - hs.applyfull(z), lam * (1 - 2e-5), np.zeros(n), 1e-8
        )
        zr = z + delta
        del dh
    hzr = hs.applyfull(zr)
    if abs(hzr - m.bvec).max() > lam + 1e-10:
        raise ArithmeticError("Invalid full-domain feasible anchor")
    state["anchor"] = _sparse(zr)
    U = abs(zr).sum()
    px = np.flatnonzero((z * zr > 0) & (abs(z) > 1e-8))
    py = np.flatnonzero(abs(y) > 1e-8)
    fractions = (0.79, 0.68, 0.86)
    fraction = fractions[int(state.get("face_attempt", 0)) % len(fractions)]
    k = min(3000, int(fraction * min(len(px), len(py))))
    if k < 1:
        return None
    S = px[np.argsort(-abs(z[px]))[:k]]
    cand = py[np.argsort(-abs(y[py]))[: min(len(py), int(1.23 * k) + 15)]]

    def B(r, c):
        out = np.empty((len(r), len(c)))
        for b0 in range(0, len(r), 72):
            _time_left(deadline)
            out[b0 : b0 + 72] = m.block(r[b0 : b0 + 72], c) / w[c]
        return out

    _time_left(deadline)
    H0 = B(cand, S)
    weight = np.clip((abs(y[cand]) / np.median(abs(y[cand]))) ** 0.35, 0.2, 4.0)
    _, piv = linalg.qr(
        np.asfortranarray(H0.T * weight),
        pivoting=True,
        mode="r",
        overwrite_a=True,
        check_finite=False,
    )
    pick = piv[:k]
    T = cand[pick]
    sg = np.sign(z[S])
    st = np.sign(y[T])
    G = np.asfortranarray(H0[pick] * sg)
    # Checkpointed basis statuses refer to this ordered core.
    core_hash = hashlib.sha256(
        S.astype("<i4").tobytes() + T.astype("<i4").tobytes()
    ).hexdigest()
    active = state.get("active", {}) if state.get("core_hash") == core_hash else {}
    state["core_hash"] = core_hash
    LU = linalg.lu_factor(G, overwrite_a=True, check_finite=False)
    del H0, G
    sol = lambda r, trans=0: linalg.lu_solve(LU, r, trans=trans, check_finite=False)
    x0 = sol(m.bvec[T] + lam * st)
    zbase = np.zeros(n)
    zbase[S] = x0 * sg
    hz0 = hs.applyfull(zbase)
    zrem = zr.copy()
    zrem[S] = 0.0
    hrem = hs.applyfull(zrem)
    lp = highs._Highs()
    for key, val in [
        ("output_flag", False),
        ("threads", 1),
        ("presolve", "off"),
        ("solver", "simplex"),
        ("simplex_strategy", 1),
        ("primal_feasibility_tolerance", 1e-8),
        ("dual_feasibility_tolerance", 1e-8),
    ]:
        lp.setOptionValue(key, val)
    lp.addCols(
        1,
        np.array([U * 1.2 - x0.sum()]),
        np.zeros(1),
        np.ones(1),
        0,
        np.zeros(2, np.int32),
        np.empty(0, np.int32),
        np.empty(0),
    )
    D = (zr[S] * sg - x0)[:, None]
    # Column tags -1 anchor, -2-i = restored active-row slack, j>=0 = signed pixel coefficient.
    tag = np.array([-1])
    sign = np.array([0.0])
    caps = np.array([1.0])
    R = np.array([], int)
    Z = np.array([], int)
    rp = np.array([], np.int32)
    zp = np.array([], np.int32)
    F = np.empty((0, k))
    rw = np.zeros(n, bool)
    rw[T] = True
    zw = np.zeros(k, bool)
    qw = np.zeros(k, bool)
    cw = np.zeros((2, n), bool)
    cw[(sg < 0).astype(int), S] = True
    cap0 = max(2.0, 2 * np.max(abs(z)))

    def addcols(cc, ss, qq):
        nonlocal D, tag, sign, caps
        cc = np.asarray(cc, int)
        qq = np.asarray(qq, int)
        cnt = len(cc) + len(qq)
        if not cnt:
            return
        total = len(tag) + cnt
        if total * lp.getNumRow() > 5_000_000 or total * k > 9_000_000:
            raise ArithmeticError("Working column storage limit")
        rhs = np.empty((k, cnt), order="F")
        if len(cc):
            rhs[:, : len(cc)] = B(T, cc) * ss
        if len(qq):
            rhs[:, len(cc) :] = 0.0
            rhs[qq, len(cc) + np.arange(len(qq))] = st[qq]
        d = -sol(rhs)
        price = d.sum(0) + np.r_[np.ones(len(cc)), np.zeros(len(qq))]
        nr = lp.getNumRow()
        A = np.empty((cnt, nr))
        if len(R):
            bb = F @ d
            if len(cc):
                bb[:, : len(cc)] += B(R, cc) * ss
            A[:, rp] = bb.T
        if len(Z):
            A[:, zp] = d[Z].T
        ub = np.r_[np.full(len(cc), cap0), np.full(len(qq), 2 * lam)]
        lp.addCols(
            cnt,
            price,
            np.zeros(cnt),
            ub,
            cnt * nr,
            np.arange(cnt + 1, dtype=np.int32) * nr,
            np.tile(np.arange(nr, dtype=np.int32), cnt),
            A.ravel(),
        )
        D = np.c_[D, d]
        tag = np.r_[tag, cc, -2 - qq]
        sign = np.r_[sign, ss, np.zeros(len(qq))]
        caps = np.r_[caps, ub]
        cw[(ss < 0).astype(int), cc] = True
        qw[qq] = True

    def addrows(rr, zz):
        nonlocal R, Z, F, rp, zp
        rr = np.asarray(rr, int)
        zz = np.asarray(zz, int)
        nc = len(tag)
        nr = len(rr) + len(zz)
        if not nr:
            return
        if (lp.getNumRow() + nr) * nc > 5_000_000 or (len(R) + len(rr)) * k > 9_000_000:
            raise ArithmeticError("Working row storage limit")
        ptr = lp.getNumRow()
        mat = np.empty((nr, nc))
        l = np.empty(nr)
        u = np.empty(nr)
        if len(rr):
            e = B(rr, S) * sg
            out = e @ D
            out[:, 0] += hrem[rr]
            ic = np.flatnonzero(tag >= 0)
            if len(ic):
                out[:, ic] += B(rr, tag[ic]) * sign[ic]
            mat[: len(rr)] = out
            rhs = m.bvec[rr] - hz0[rr]
            l[: len(rr)] = rhs - lam
            u[: len(rr)] = rhs + lam
            R = np.r_[R, rr]
            F = np.r_[F, e]
            rp = np.r_[rp, np.arange(ptr, ptr + len(rr), dtype=np.int32)]
            rw[rr] = True
        if len(zz):
            mat[len(rr) :] = D[zz]
            l[len(rr) :] = -x0[zz]
            u[len(rr) :] = np.inf
            Z = np.r_[Z, zz]
            zp = np.r_[zp, np.arange(ptr + len(rr), ptr + nr, dtype=np.int32)]
            zw[zz] = True
        lp.addRows(
            nr,
            l,
            u,
            nr * nc,
            np.arange(nr + 1, dtype=np.int32) * nc,
            np.tile(np.arange(nc, dtype=np.int32), nr),
            mat.ravel(),
        )

    s0 = np.flatnonzero(z)
    s0 = s0[~cw[(z[s0] < 0).astype(int), s0]]
    t1 = np.flatnonzero(y)
    t1 = t1[~rw[t1]]
    if active:
        ct = np.array(active["columns"], np.intp)
        cs = np.array(active["signs"], float)
        qt = np.array(active["released"], np.intp)
        nr = np.array(active["rows"], np.intp)
        nz = np.array(active["nonnegative"], np.intp)
        if (
            len(ct) != len(cs)
            or len(ct) + len(qt) + len(nr) + len(nz) > 17000
            or np.any((ct < 0) | (ct >= n))
            or np.any((nr < 0) | (nr >= n))
            or np.any((qt < 0) | (qt >= k))
            or np.any((nz < 0) | (nz >= k))
            or not np.isin(cs, [-1.0, 1.0]).all()
        ):
            raise ValueError("Malformed active-face warm start")
        addcols(ct, cs, qt)
        addrows(nr, nz)
        cap = np.array(active["caps"], float)
        if len(cap) != len(ct) or not np.isfinite(cap).all() or np.any(cap <= 0):
            raise ValueError("Invalid column bounds")
        ix = np.arange(1, len(ct) + 1, dtype=np.int32)
        if len(ix):
            lp.changeColsBounds(len(ix), ix, np.zeros(len(ix)), cap)
            caps[ix] = cap
        enum = {int(v): v for v in highs.HighsBasisStatus.__members__.values()}
        bb = highs.HighsBasis()
        bc = active["cb"]
        br = active["rb"]
        if len(bc) == lp.getNumCol() and len(br) == lp.getNumRow():
            bb.col_status = [enum[int(v)] for v in bc]
            bb.row_status = [enum[int(v)] for v in br]
            lp.setBasis(bb)
    else:
        addcols(s0, np.sign(z[s0]), np.empty(0, int))
        addrows(t1, np.flatnonzero(x0 < -2e-7))

    def save_basis():
        bb = lp.getBasis()
        cc = np.flatnonzero(tag >= 0)
        qq = np.flatnonzero(tag < -1)
        corder = np.r_[0, cc, qq]
        rorder = np.r_[rp, zp]
        bc = np.array([int(v) for v in bb.col_status])
        br = np.array([int(v) for v in bb.row_status])
        state["active"] = {
            "columns": tag[cc].tolist(),
            "signs": sign[cc].tolist(),
            "caps": caps[cc].tolist(),
            "released": (-2 - tag[qq]).tolist(),
            "rows": R.tolist(),
            "nonnegative": Z.tolist(),
            "cb": bc[corder].tolist() if bb.valid and len(bc) == len(corder) else [],
            "rb": br[rorder].tolist() if bb.valid and len(br) == len(rorder) else [],
        }

    def pack(v):
        dd = np.zeros_like(a)
        dd[ii, jj] = dd[jj, ii] = v / w
        return dd

    for it in range(160):
        rem = _time_left(deadline)
        if lp.getNumRow() * lp.getNumCol() > 5_000_000:
            raise ArithmeticError("Restricted LP storage limit")
        lp.setOptionValue("time_limit", lp.getRunTime() + rem)
        lp.run()
        status = lp.getModelStatus()
        pivots = max(0, int(lp.getInfo().simplex_iteration_count))
        state["simplex_iterations"] = int(state.get("simplex_iterations", 0)) + pivots
        if status == highs.HighsModelStatus.kOptimal:
            state["pricing_rounds"] = int(state.get("pricing_rounds", 0)) + 1
        save_basis()
        _publish(progress)
        if status == highs.HighsModelStatus.kTimeLimit:
            raise TimeoutError
        if status != highs.HighsModelStatus.kOptimal:
            return None
        hsln = lp.getSolution()
        v = np.asarray(hsln.col_value)
        d = np.asarray(hsln.row_dual)
        xs = x0 + D @ v
        xx = v[0] * zrem
        xx[S] += xs * sg
        ic = np.flatnonzero(tag >= 0)
        np.add.at(xx, tag[ic], v[ic] * sign[ic])
        yy = np.zeros(n)
        yy[R] = -d[rp]
        gamma = np.zeros(k)
        gamma[Z] = d[zp]
        yy[T] = sol(-np.ones(k) - F.T @ yy[R] + gamma, 1)
        out = envelope_result(
            a,
            b,
            lam * scale,
            pack(xx) / scale,
            pack(yy) / scale**2,
            tol,
            started,
            "full_pixel_metric_active_face",
            it,
        )
        if out:
            # A projected basic solution can retain roundoff on a coefficient
            # that has hit zero. A square sparse pair also initializes the
            # neighbouring penalty's path. Recheck every proposed cleanup.
            for cutoff in (1e-11, 1e-10, 1e-9):
                primal_nonzero = abs(xx / w) > cutoff
                dual_nonzero = abs(yy) > cutoff
                if (
                    not primal_nonzero.any()
                    or primal_nonzero.sum() != dual_nonzero.sum()
                ):
                    continue
                if np.any((xx != 0) & ~primal_nonzero) or np.any(
                    (yy != 0) & ~dual_nonzero
                ):
                    clean = envelope_result(
                        a,
                        b,
                        lam * scale,
                        pack(np.where(primal_nonzero, xx, 0.0)) / scale,
                        pack(np.where(dual_nonzero, yy, 0.0)) / scale**2,
                        min(tol, 1e-9),
                        started,
                        "full_pixel_metric_active_face",
                        it,
                    )
                    if clean is None:
                        continue
                    out = clean
                break
            out.metadata["proposal_iterations"] = state.get("iterations", 0)
            out.metadata["pricing_rounds"] = it
            out.metadata["eliminated_rank"] = k
            return out
        res = hs.applyfull(xx) - m.bvec
        g = hs.applyfull(yy)
        sg2 = -np.sign(g)
        cn = _largest(abs(g), ~cw[(sg2 < 0).astype(int), coords], 1 + 3e-9, 80)
        rn = _largest(abs(res), ~rw, lam + 3e-9, 80)
        dn = _largest(-xs, ~zw, 3e-9, 80)
        qn = _largest(-st * yy[T], ~qw, 3e-9, 80)
        native_red = np.asarray(hsln.col_dual)
        cap = ic[
            (v[ic] > caps[ic] - 0.0000001) & (native_red[ic] < -2e-8) & (caps[ic] < U)
        ]
        if not (len(cn) or len(rn) or len(dn) or len(qn) or len(cap)):
            return
        if len(cap):
            caps[cap] = np.minimum(U, 4 * caps[cap])
            lp.changeColsBounds(
                len(cap), cap.astype(np.int32), np.zeros(len(cap)), caps[cap]
            )
        addcols(cn, sg2[cn], qn)
        addrows(rn, dn)


def solve(
    first,
    second,
    penalty,
    *,
    tol=1e-6,
    seconds=900,
    state=None,
    warm=None,
    dual_warm=None,
    progress=None,
):
    """Return a certified fit or None at the time/memory limit.

    The optional, mutable state is JSON-serializable and specific to these
    two covariances and this penalty. On a piecemeal run pass the same state
    back with another budget. Sparse numerical proposals are never outputs.
    """
    started = perf_counter()
    if seconds <= 0 or tol <= 0 or penalty <= 0:
        return None
    a = np.ascontiguousarray(first, dtype=float)
    b = np.ascontiguousarray(second, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError("Expected square covariance matrices of equal order")
    scale = max(abs(a).max(), abs(b).max())
    if not np.isfinite(scale) or scale <= 0:
        return None
    dl = started + seconds
    signature = hashlib.sha256()
    signature.update(a.tobytes())
    signature.update(b.tobytes())
    signature.update(float(penalty).hex().encode("ascii"))
    key = signature.hexdigest()
    if state is None:
        state = {}
    if state.get("signature") != key or state.get("version") != 1:
        state.clear()
        state.update(version=1, signature=key)
    inherited = "proposal" in state or "active" in state
    m = _Master(a / scale, b / scale)
    try:
        z, y = _propose(
            m,
            penalty / scale,
            state,
            dl,
            None if warm is None else scale * warm,
            None if dual_warm is None else scale**2 * dual_warm,
            progress,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            fit = _price_face(
                a, b, m, scale, penalty / scale, z, y, state, dl, tol, started, progress
            )
        if fit is not None:
            return fit
    except TimeoutError:
        _publish(progress)
        return None
    except (KeyError, IndexError, TypeError, ValueError):
        # Recover one malformed incoming numerical warm start within the same
        # wall-clock budget. A newly initialized solve cannot recurse again.
        if inherited:
            state.clear()
            return solve(
                a,
                b,
                penalty,
                tol=tol,
                seconds=max(0.0, dl - perf_counter()),
                state=state,
                warm=warm,
                dual_warm=dual_warm,
                progress=progress,
            )
        return None
    except (ArithmeticError, linalg.LinAlgError, linalg.LinAlgWarning):
        pass
    if state.get("face_ready"):
        # Pricing or factorization failed while budget remained. Keep the
        # sparse proximal pair, then try a different square block on retry.
        for name in ("active", "core_hash", "anchor", "face_ready"):
            state.pop(name, None)
        state["face_attempt"] = int(state.get("face_attempt", 0)) + 1
        state["refine_until"] = int(state.get("iterations", 0)) + 35
    _publish(progress)
    return None
