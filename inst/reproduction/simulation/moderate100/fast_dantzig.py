"""Incremental ranged-row simplex for the archived symmetric Dantzig problem.

Only certified answers replace the archived engine. Both separation oracles use
the complete symmetric matrix and the archive's primal and dual tolerances.
All bases and intermediate results live in the worker's memory.
"""
from collections import OrderedDict
from contextvars import ContextVar
import os
from time import perf_counter

import numpy as np
from scipy.optimize._highspy import _core as highs


def _operator(a, s1, s2):
    prod = (s1 @ a) @ s2
    return (prod + prod.T) * 0.5


def _pricing_operator(a, s1, s2):
    """Price every coordinate, exploiting exact zero rows of a symmetric LP iterate."""
    if len(a) < 400:
        return _operator(a, s1, s2)
    active = np.flatnonzero(np.any(a != 0, axis=1))
    if len(active) > .55 * len(a):
        return _operator(a, s1, s2)
    # The primal and multiplier matrices assembled below are symmetric.
    # Zero rows are therefore also zero columns. The image is still p by p.
    prod = (s1[:, active] @ a[np.ix_(active, active)]) @ s2[active, :]
    return (prod + prod.T) * 0.5


def _largest(scores, eligible, threshold, count):
    indices = np.flatnonzero(eligible & (scores > threshold))
    if len(indices) > count:
        indices = indices[np.argpartition(scores[indices], -count)[-count:]]
    return np.sort(indices)


class _Master:
    def __init__(self, s1, s2):
        self.s1 = np.asarray(s1)
        self.s2 = np.asarray(s2)
        self.i, self.j = np.triu_indices(len(s1))
        self.weight = np.where(self.i == self.j, 1., 2.)
        self.b = self.s1 - self.s2
        self.bvec = self.b[self.i, self.j]
        self.lzero = float(np.max(np.abs(self.bvec)))
        self.rows = np.empty(0, dtype=np.int32)
        self.row_seen = np.zeros(len(self.i), bool)
        self.cols = np.empty(0, dtype=np.int32)
        self.signs = np.empty(0)
        self.native_cols = np.empty(0, dtype=np.int32)
        self.col_seen = np.zeros((2, len(self.i)), bool)
        self.lp = highs._Highs()
        for name, value in (('output_flag', False), ('threads', 1),
                            ('presolve', 'off'), ('solver', 'simplex'),
                            ('primal_feasibility_tolerance', 1e-9),
                            ('dual_feasibility_tolerance', 1e-9),
                            ('small_matrix_value', 1e-12)):
            self.lp.setOptionValue(name, value)
        self.lam = None

    def block(self, rows, cols):
        i = self.i[rows, None]
        j = self.j[rows, None]
        k = self.i[cols]
        l = self.j[cols]
        s, t = self.s1, self.s2
        return 0.5 * (s[i,k]*t[j,l] + t[i,k]*s[j,l] +
                      (k!=l)*(s[i,l]*t[j,k] + t[i,l]*s[j,k]))

    def add_rows(self, ids):
        ids = np.asarray(ids, dtype=np.int32)
        n, k = len(ids), len(self.cols)
        if not n:
            return
        start = len(self.rows)
        coeff = self.block(ids, self.cols) * self.signs
        b = self.bvec[ids]
        self.lp.addRows(n, b-self.lam, b+self.lam, n*k,
                        np.arange(n+1, dtype=np.int32)*k,
                        np.tile(self.native_cols,n), coeff.ravel())
        # Two row-local artificial columns maintain feasibility of every
        # restricted master. Their values are excluded from the final primal
        # matrix. The original-problem certificate also checks their removal.
        m = 2*n
        penalty = max(10., 100./max(1e-12, np.max(np.abs(self.s1))*np.max(np.abs(self.s2))))
        self.lp.addCols(m, np.full(m,penalty), np.zeros(m), np.full(m,np.inf), m,
                        np.arange(m+1, dtype=np.int32),
                        np.repeat(np.arange(start,start+n,dtype=np.int32),2),
                        np.tile([1.,-1.],n))
        self.rows = np.r_[self.rows, ids]
        self.row_seen[ids] = True

    def add_cols(self, ids, signs):
        ids = np.asarray(ids, dtype=np.int32)
        signs = np.asarray(signs, dtype=float)
        n, k = len(ids), len(self.rows)
        if not n:
            return
        offset = self.lp.getNumCol()
        coeff = self.block(self.rows, ids) * signs
        self.lp.addCols(n, self.weight[ids], np.zeros(n), np.full(n,np.inf), n*k,
                        np.arange(n+1,dtype=np.int32)*k,
                        np.tile(np.arange(k,dtype=np.int32),n),
                        np.ascontiguousarray(coeff.T).ravel())
        self.native_cols = np.r_[self.native_cols, np.arange(offset,offset+n,dtype=np.int32)]
        self.cols = np.r_[self.cols,ids]
        self.signs = np.r_[self.signs,signs]
        self.col_seen[(signs<0).astype(int),ids] = True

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
        for step in range(150):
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
            residual = np.abs((_pricing_operator(primal,self.s1,self.s2)-self.b)[self.i,self.j])
            maxres = float(np.max(residual))
            gradient = _pricing_operator(dual,self.s1,self.s2)[self.i,self.j]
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
            batch = min(140,max(24,(len(self.cols)+len(self.rows))//8))
            rows = _largest(residual,~self.row_seen,lam+1e-9*max(1.,self.lzero),batch)
            cols = _largest(magnitude,available,1.+1e-9,batch)
            if not len(rows) and not len(cols):
                break
            if (len(self.rows)+len(rows))*(len(self.cols)+len(cols)) > entry_cap:
                break
            self.add_cols(cols,signs[cols])
            self.add_rows(rows)
        return None


_cache = OrderedDict()
_sample_low_rho = ContextVar('sample_covariance_low_rho',default=False)


def clear():
    _cache.clear()


def solve(s1,s2,lam,*,tol=1e-6,warm=None,dual_warm=None,seconds=5.,entry_cap=750000):
    """Return a certified archive SolveResult, or None if a fallback is needed."""
    from solver import SolveResult
    if lam < 0:
        raise ValueError('lambda must be nonnegative')
    lzero = float(np.max(np.abs(s1-s2)))
    if lam >= lzero:
        return SolveResult(np.zeros_like(s1),'zero_optimum',0,0.,lzero,0.,lzero,0.,0.,0.)
    key = (id(s1),id(s2))
    if key not in _cache:
        _cache[key] = _Master(s1,s2)
    _cache.move_to_end(key)
    state = _cache[key]
    result = state.solve(lam,tol,warm,dual_warm,seconds,entry_cap)
    while len(_cache)>1 and (len(_cache)>12 or
            sum(len(v.rows)*len(v.cols) for v in _cache.values())>1100000):
        _cache.popitem(last=False)
    if result is None:
        _cache.pop(key,None)
    return result


def envelope_result(s1,s2,lam,x,y,tol,started,engine,iterations=0):
    """Re-evaluate the complete archived primal/dual pair independently."""
    from solver import SolveResult
    if x is None or y is None or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    target = s1-s2
    lzero = float(np.max(np.abs(target)))
    residual = float(np.max(np.abs(_operator(x,s1,s2)-target)))
    dual = y/max(1.,float(np.max(np.abs(_operator(y,s1,s2)))))
    objective = float(np.sum(np.abs(x)))
    lower = max(0.,float(-np.sum(target*dual)-lam*np.sum(np.abs(dual))))
    gap = abs(objective-lower)/max(1.,objective,lower)
    violation = max(0.,residual-lam)
    if not (np.isfinite(residual) and violation<=1e-8*max(1.,lzero) and gap<=tol):
        return None
    return SolveResult(x,'certified_primal_dual',iterations,objective,residual,
        violation,lzero,perf_counter()-started,lower,gap,
        dict(dual=dual,numerical_engine=engine,full_unrestricted_certificate=True))


def solve_face(s1,s2,lam,*,tol,warm,dual_warm,seconds=85.,
               linesearch=False,recovery_seconds=0.):
    """Propose faces with D-trace/PDHG and certify the complete LP."""
    from dantzig_face_simplex import simplex_polish_dantzig_face
    from solver import symmetric_dtrace_seed
    import newton_dantzig
    started = perf_counter()
    if np.min(np.diag(s1))<=0 or np.min(np.diag(s2))<=0:
        return None
    seed, _ = symmetric_dtrace_seed(s1,s2,lam,initial=warm,
                                    max_iter=500,kkt_tolerance=1e-7)
    # At a D-trace solution, nonzero coordinates have exactly binding
    # Dantzig boxes, with box sign opposite to the coefficient sign.
    n_active = np.count_nonzero(np.triu(np.abs(seed)>1e-9))
    if 0 < n_active <= 600:
        guess = simplex_polish_dantzig_face(s1,s2,lam,seed,-np.sign(seed),
                    max_pivots=250,max_basis=900,time_limit=1.5,gap_tol=tol)
        result = envelope_result(s1,s2,lam,guess.get('x'),guess.get('dual'),tol,
                    started,'Dtrace_feasible_face_simplex',guess['iterations'])
        if result is not None:
            return result
    remaining = seconds-(perf_counter()-started)
    if remaining<=0:
        return None
    def polish(x,y):
        return newton_dantzig.reduced_face(s1,s2,lam,x,y)
    candidate = newton_dantzig.pdhg_face(s1,s2,lam,seed,dual_warm,
                               seconds=remaining,polish=polish,linesearch=linesearch)
    engine = ('equilibrated_PDHG_linesearch_active_face' if linesearch else
              'equilibrated_PDHG_active_face')
    result = envelope_result(s1,s2,lam,candidate['x'],candidate['dual'],tol,started,
                             engine,candidate['iterations'])
    if result is not None:
        return result
    # Optional recovery of an unresolved fit starts from its last primal/dual
    # pair at the same lambda. The controller enables it only for a retry.
    # Recheck the unrestricted program before a repaired result is released.
    if recovery_seconds > 0:
        deadline = perf_counter()+recovery_seconds
        total = candidate['iterations']
        while perf_counter()<deadline:
            candidate = newton_dantzig.pdhg_face(
                s1,s2,lam,candidate['x'],candidate['dual'],max_steps=100000,
                seconds=deadline-perf_counter(),polish=polish,linesearch=not linesearch)
            total += candidate['iterations']
            result = envelope_result(s1,s2,lam,candidate['x'],candidate['dual'],
                                     tol,started,'continued_PDHG_active_face',total)
            if result is not None:
                return result
    candidate = newton_dantzig.solve(s1,s2,lam,candidate['x'],candidate['dual'],
                                     seconds=30.,polish=polish)
    return envelope_result(s1,s2,lam,candidate['x'],candidate['dual'],tol,started,
                           'proximal_Newton_active_face',candidate['outer'])


def install(methods_ssqda, fallback=None):
    """Patch the archive's two D solver entries in memory once per process.

    An optional alternate engine has the solve() signature and returns a
    certified SolveResult or None. The original archive engines run last.
    """
    if getattr(methods_ssqda,'_incremental_dantzig_installed',False):
        return
    original_cg = methods_ssqda.solve_d_column_generation
    original_cert = methods_ssqda.solve_d_certified
    original_clear = methods_ssqda.clear_caches
    original_fit_d = methods_ssqda._fit_d
    recovery_seconds = float(os.getenv('SSQDA_DANTZIG_RECOVERY_SECONDS','0'))
    if not np.isfinite(recovery_seconds) or recovery_seconds<0:
        raise ValueError('SSQDA_DANTZIG_RECOVERY_SECONDS must be finite and nonnegative')

    def fit_d(entry,family,rho,cfg):
        token = _sample_low_rho.set(family=='sample' and rho<=.100000000001)
        try:
            return original_fit_d(entry,family,rho,cfg)
        finally:
            _sample_low_rho.reset(token)

    def wrap(original):
        def wrapped(s1,s2,lam,**options):
            started = perf_counter()
            args = dict(tol=options.get('tol',1e-6),
                        warm=options.get('initial',options.get('initial_support')),
                        dual_warm=options.get('dual_initial',options.get('initial_dual')))
            high = lam >= .15*np.max(np.abs(s1-s2))
            result = solve(s1,s2,lam,seconds=.35 if high else .04,**args)
            if result is None and fallback is not None:
                result = fallback(s1,s2,lam,**args)
            if result is None:
                try:
                    result = solve_face(s1,s2,lam,linesearch=_sample_low_rho.get(),
                                        recovery_seconds=recovery_seconds,**args)
                except (np.linalg.LinAlgError,FloatingPointError):
                    # Singular active systems are candidate-generation
                    # failures. The archived full solver still gets its turn.
                    result = None
            if result is None:
                result = original(s1,s2,lam,**options)
            result.seconds = perf_counter()-started
            return result
        return wrapped

    def clear_all():
        clear()
        original_clear()

    methods_ssqda.solve_d_column_generation = wrap(original_cg)
    methods_ssqda.solve_d_certified = wrap(original_cert)
    methods_ssqda._fit_d = fit_d
    methods_ssqda.clear_caches = methods_ssqda.clear_cache = clear_all
    methods_ssqda._incremental_dantzig_installed = True
