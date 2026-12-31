"""A rescaled active-set LP for the spatial-sign and sample-covariance Dantzig paths."""
from collections import OrderedDict
from time import perf_counter

import numpy as np
from fast_dantzig import _Master, _largest, envelope_result, highs
from pixel_seed_master import _operator


class _ImageMaster(_Master):
    def add_rows(self, ids):
        offset = self.lp.getNumCol()
        super().add_rows(ids)
        # Correlated pixel features can have large optimal dual multipliers.
        # Increase the cost of the restricted master's artificial columns.
        # No artificial variable enters the primal/dual acceptance test.
        count = 2 * len(ids)
        ids_added = np.arange(offset, offset+count, dtype=np.int32).reshape(-1,2)
        self.artificial = (np.vstack((self.artificial,ids_added))
                           if hasattr(self,'artificial') else ids_added)
        if count:
            indices = np.arange(offset, offset + count, dtype=np.int32)
            self.lp.changeColsCost(count, indices, np.full(count, 1e5))


    def trim(self, sol):
        """Discard inactive rows and nonbasic columns while preserving the optimal basis."""
        basis = self.lp.getBasis()
        col_basic = np.fromiter((int(v)==1 for v in basis.col_status), bool)
        row_basic = np.fromiter((int(v)==1 for v in basis.row_status), bool)
        reduced = np.asarray(sol.col_dual)[self.native_cols]
        lower = self.bvec[self.rows] - self.lam
        upper = self.bvec[self.rows] + self.lam
        row_values = np.asarray(sol.row_value)
        drop_rows = (row_basic & (row_values > lower+1e-7) & (row_values < upper-1e-7)
                     & ~np.any(col_basic[self.artificial],axis=1))
        drop_cols = (~col_basic[self.native_cols]) & (reduced > .002)
        remove = np.r_[self.native_cols[drop_cols], self.artificial[drop_rows].ravel()]
        if not len(remove): return
        row_ids = np.flatnonzero(drop_rows).astype(np.int32)
        if len(row_ids):
            self.lp.deleteRows(len(row_ids),row_ids)
        self.lp.deleteCols(len(remove),np.sort(remove))
        retained = np.ones(len(col_basic),bool)
        retained[remove] = False
        remap = np.cumsum(retained,dtype=np.int32)-1
        self.row_seen[self.rows[drop_rows]] = False
        self.col_seen[(self.signs[drop_cols]<0).astype(int),self.cols[drop_cols]] = False
        self.artificial = remap[self.artificial[~drop_rows]]
        self.rows = self.rows[~drop_rows]
        self.native_cols = remap[self.native_cols[~drop_cols]]
        self.cols = self.cols[~drop_cols]
        self.signs = self.signs[~drop_cols]

    def solve(self, lam, tol, warm, dual_warm, seconds, entry_cap):
        from solver import SolveResult
        started = perf_counter()
        self.lam = float(lam)
        b = self.bvec[self.rows]
        for ix, val in enumerate(b):
            self.lp.changeRowBounds(ix,val-lam,val+lam)
        if not len(self.rows):
            ids = _largest(np.abs(self.bvec), ~self.row_seen, lam, 40)
            self.add_rows(ids)
            self.add_cols(ids,np.sign(self.bvec[ids]))
        if warm is not None and np.shape(warm) == self.s1.shape:
            w = warm[self.i,self.j]
            sign = np.sign(w)
            ids = _largest(np.abs(w), ~self.col_seen[(sign<0).astype(int),np.arange(len(w))],
                           1e-9, 256)
            self.add_cols(ids,sign[ids])
        if dual_warm is not None and np.shape(dual_warm) == self.s1.shape:
            ids = _largest(np.abs(dual_warm[self.i,self.j]), ~self.row_seen, 1e-9, 256)
            self.add_rows(ids)
        iterations = 0
        arange = np.arange(len(self.i))
        for step in range(2000):
            remaining = seconds-(perf_counter()-started)
            if remaining <= 0 or len(self.rows)*len(self.cols) > entry_cap:
                break
            # HiGHS counts time cumulatively across run() on a retained model.
            self.lp.setOptionValue('time_limit', self.lp.getRunTime()+remaining)
            self.lp.run()
            if self.lp.getModelStatus() != highs.HighsModelStatus.kOptimal:
                break
            iterations += self.lp.getInfo().simplex_iteration_count
            sol = self.lp.getSolution()
            values = np.asarray(sol.col_value)[self.native_cols]*self.signs
            packed = np.bincount(self.cols,weights=values,minlength=len(self.i))
            primal = np.zeros_like(self.b)
            primal[self.i,self.j] = packed
            primal[self.j,self.i] = packed
            dual = np.zeros_like(self.b)
            r, c = self.i[self.rows],self.j[self.rows]
            y = np.asarray(sol.row_dual)
            dual[r,c] = dual[c,r] = y/self.weight[self.rows]
            residual = np.abs((_operator(primal,self.s1,self.s2)-self.b)[self.i,self.j])
            maxres = float(np.max(residual))
            gradient = _operator(dual,self.s1,self.s2)[self.i,self.j]
            magnitude = np.abs(gradient)
            scale = max(1.,float(np.max(magnitude)))
            obj = float(np.sum(np.abs(primal)))
            lower = max(0.,float((self.bvec[self.rows]@y-lam*np.sum(np.abs(y)))/scale))
            gap = abs(obj-lower)/max(1.,obj,lower)
            if maxres-lam <= 1e-8*max(1.,self.lzero) and gap <= tol:
                return SolveResult(primal,'certified_column_generation',iterations,obj,maxres,
                    max(0.,maxres-lam),self.lzero,perf_counter()-started,lower,gap,
                    dict(dual=-dual/scale,full_unrestricted_certificate=True,
                         numerical_engine='incremental_ranged_simplex',rounds=step+1,
                         n_active_rows=len(self.rows),n_signed_columns=len(self.cols)))
            signs = np.where(gradient<0,-1.,1.)
            available = ~self.col_seen[(signs<0).astype(int),arange]
            batch = min(35, max(8, (len(self.cols)+len(self.rows))//24))
            rows = _largest(residual,~self.row_seen,lam+1e-9*max(1.,self.lzero),batch)
            cols = _largest(magnitude,available,1.+1e-9,batch)
            if not len(rows) and not len(cols):
                break
            if (len(self.rows)+len(rows))*(len(self.cols)+len(cols)) > entry_cap:
                break
            if len(self.cols) > 3*max(30, np.count_nonzero(values)) and step%4 == 0:
                self.trim(sol)
            self.add_cols(cols,signs[cols])
            self.add_rows(rows)
        return None


_cache = OrderedDict()


def clear():
    _cache.clear()


def solve(first, second, penalty, *, tol, warm=None, dual_warm=None, seconds=14):
    """Return a certificate in original units or None for the caller's fallback."""
    start = perf_counter()
    key = id(first), id(second)
    if key not in _cache:
        scale = max(np.abs(first).max(), np.abs(second).max())
        if not np.isfinite(scale) or scale <= 0:
            return None
        if len(_cache) >= 2:
            _cache.popitem(last=False)
        # Keep the input references alongside the master so identity-based
        # cache keys cannot be recycled for other fitting samples.
        _cache[key] = first, second, scale, _ImageMaster(first / scale, second / scale)
    _cache.move_to_end(key)
    _, _, scale, master = _cache[key]
    result = master.solve(
        penalty / scale, tol, None if warm is None else scale * warm,
        None if dual_warm is None else scale**2 * dual_warm, seconds, 3_000_000)
    if result is None:
        del _cache[key]
        return None
    # K_new(X) = K_old(X) / scale^2 and b_new = b_old / scale.
    # The normalized solution is scale * D.  Its LP dual is scale^2 * Y.
    return envelope_result(
        first, second, penalty, result.x / scale, result.metadata['dual'] / scale**2,
        tol, start, 'rescaled_pixel_active_set', result.iterations)
