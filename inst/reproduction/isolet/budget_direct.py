"""Bound each nontrivial Dantzig path point while retaining the archive's grid."""
from fractions import Fraction
import multiprocessing as mp
import os
from time import monotonic
from unittest.mock import patch

import numpy as np


def _exact_variance(column):
    values, counts = np.unique(column, return_counts=True)
    pairs = [(Fraction(float(v)), int(c)) for v, c in zip(values, counts)]
    n = len(column)
    total = sum(v*c for v, c in pairs)
    return (sum(v*v*c for v, c in pairs) - total*total/n)/(n-1)


def _constant_witness(x, y):
    # When either class is constant at j, the full sample Dantzig image has
    # (j,j)=0 for every D. The signed unit diagonal is a separating dual ray.
    # Compute the variance difference exactly for the strongest such coordinate.
    parts = [x[y == k] for k in (0, 1)]
    const = [np.ptp(part, axis=0) == 0 for part in parts]
    ids = np.flatnonzero(const[0] | const[1])
    if not len(ids):
        return None
    var = [part[:,ids].var(axis=0, ddof=1) for part in parts]
    j = int(ids[np.argmax(np.abs(var[0]-var[1]))])
    diff = _exact_variance(parts[0][:,j]) - _exact_variance(parts[1][:,j])
    return j, diff


def _failed(a, b, lam, status, seconds, **details):
    from solver import SolveResult
    lzero = float(np.max(np.abs(a-b)))
    return SolveResult(np.zeros_like(a), status, 0, 0., lzero, max(0., lzero-lam),
                       lzero, seconds, 0., float("inf"), details)


def _subsolver(link, a, b):
    from fast_dantzig import envelope_result
    from image_solver import _ImageMaster
    try:
        scale = float(max(abs(a).max(), abs(b).max()))
        master = _ImageMaster(a/scale, b/scale)
        while True:
            item = link.recv()
            if item is None:
                return
            lam, tol, warm, dual, seconds = item
            t = monotonic()
            fit = master.solve(lam/scale, tol,
                               None if warm is None else warm*scale,
                               None if dual is None else dual*scale**2,
                               seconds, 6_500_000)
            if fit is None:
                status = master.lp.getModelStatus().name
                link.send(("time_limit" if status == "kTimeLimit" or monotonic()-t >= seconds
                           else "unresolved_certificate", None))
                continue
            verified = envelope_result(a, b, lam, fit.x/scale, fit.metadata["dual"]/scale**2,
                                       tol, t, "budgeted_retained_simplex", fit.iterations)
            link.send(("unresolved_certificate" if verified is None else "ok", verified))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        link.close()


class _BoundedPath:
    def __init__(self, a, b, seconds):
        self.a, self.b, self.seconds = a, b, seconds
        self.process = self.link = None
        self.results = {}

    def close(self):
        if self.process is None:
            return
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(2)
        self.link.close()
        self.process.close()
        self.process = self.link = None

    def solve(self, lam, tol, warm, dual):
        if lam in self.results:
            return self.results[lam]
        t = monotonic()
        if self.process is None:
            ctx = mp.get_context("spawn")
            self.link, child = ctx.Pipe()
            self.process = ctx.Process(target=_subsolver, args=(child,self.a,self.b),daemon=True)
            self.process.start()
            child.close()
        try:
            self.link.send((lam,tol,warm,dual,self.seconds))
            remaining = max(0., self.seconds-(monotonic()-t))
            if self.link.poll(remaining):
                status, result = self.link.recv()
            else:
                status, result = "time_limit", None
                self.close()
        except (EOFError, BrokenPipeError, OSError):
            status, result = "worker_exit", None
            self.close()
        if result is None:
            result = _failed(self.a,self.b,lam,status,monotonic()-t,
                             budget_seconds=self.seconds)
        self.results[lam] = result
        return result


def _run(operation, names, x, y, *args, seconds=None):
    import fast_dantzig
    import image_solver
    import methods_ssqda as module
    seconds = float(os.getenv("SSQDA_DIRECT_SECONDS","65") if seconds is None else seconds)
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("SSQDA_DIRECT_SECONDS must be finite and positive")
    fast_dantzig.install(module, fallback=image_solver.solve)
    ordinary_fit = module._fit_d
    methods = (names,) if isinstance(names,str) else names
    witness = _constant_witness(x,y) if set(methods) & {"SDAR","SM--OCov"} else None
    paths = {}

    def fit_d(entry, family, rho, cfg):
        key = family, float(rho)
        if family == "sample" and witness is not None and key not in entry["D"]:
            a,b = [g[family] for g in entry["groups"]]
            lam = float(rho*np.max(np.abs(a-b)))
            j, diff = witness
            # Leave a roundoff margin on the archive's threshold. A rounded
            # covariance may contain tiny entries on the known zero row.
            padding = 1e-10*max(1.,float(abs(diff)),lam)
            if abs(diff) > Fraction.from_float(lam+padding):
                entry["D"][key] = _failed(a,b,lam,"certified_infeasible",0.,
                    lambda_value=lam, coordinate=j, dual_ray_sign=1 if diff>0 else -1,
                    exact_sample_diagonal=str(diff), lower_bound=float(abs(diff)),
                    certificate="sample_covariance_exact_constant_within_class", attempts=[])
        return ordinary_fit(entry,family,rho,cfg)

    def solve(a,b,penalty,**options):
        tol = options["tol"]
        if penalty >= np.max(np.abs(a-b)):
            zero = np.zeros_like(a)
            return fast_dantzig.envelope_result(a,b,penalty,zero,zero,tol,monotonic(),
                                                "zero_primal_and_dual")
        key = id(a),id(b)
        if key not in paths:
            paths[key] = _BoundedPath(a,b,seconds)
        return paths[key].solve(penalty,tol,options.get("initial_support"),options.get("initial_dual"))

    try:
        with patch.object(module,"_fit_d",fit_d), patch.object(module,"solve_d_column_generation",solve):
            return operation(names,x,y,*args)
    finally:
        for path in paths.values():
            path.close()
