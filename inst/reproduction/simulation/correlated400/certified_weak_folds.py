"""Training-only certificates for the original Dantzig grid at p=400."""
import hashlib

import numpy as np
from scipy import linalg

from correlated200.certified_weak_folds import LOCATIONS, apply_beta
from correlated200.weak_d_proof import EPS, _ClassNull, _class_rows


class AffineNullProjection:
    """Project onto the sum of the two symmetric class-null matrix spaces."""

    def __init__(self, groups):
        bases = [_ClassNull(x, affine=True) for x in groups]
        u, d, vt = linalg.svd(bases[0].basis.T @ bases[1].basis,
                              full_matrices=False, check_finite=False)
        self.left = bases[0].basis @ u
        self.right = bases[1].basis @ vt.T
        # Two class nullspaces intersect when the sum of their dimensions
        # exceeds p. Use the Moore-Penrose solution of the 2x2 coefficient
        # system on their common directions. This is only the witness search,
        # never an inverse in a classifier.
        cross = np.minimum(1., np.outer(d, d))
        self.plus = .5 / (1. + cross)
        self.minus = np.divide(.5, 1. - cross, out=np.zeros_like(cross),
                               where=1. - cross > 1e-9)
        p = len(self.left)
        self.norms = [np.linalg.norm(b, 1) * (1. + 4*p*EPS)
                      for b in (self.left, self.right)]
        self.corrections = [factor.correction(b) for factor, b in
                            zip(bases, (self.left, self.right))]

    def project(self, t):
        u, v = self.left, self.right
        c0, c1 = u.T @ t @ u, v.T @ t @ v
        same = self.plus * (c0 + c1)
        opposite = self.minus * (c0 - c1)
        c0, c1 = same + opposite, same - opposite
        c0, c1 = (c0 + c0.T)*.5, (c1 + c1.T)*.5
        h = (u @ c0) @ u.T + (v @ c1) @ v.T
        return h, c0, c1

    def certificate(self, h, coefficients, target, error, radius, iteration):
        p = len(h)
        maximum = np.max(np.abs(target))
        mass = np.sum(np.abs(h))
        inner = np.sum(target * h)
        if mass == 0 or inner <= radius * mass:
            return None
        # Each coefficient matrix specifies an exact null witness after
        # correcting its basis. Charge the correction in entrywise l1 norm.
        guard = 1. + 8*h.size*EPS
        sizes = [guard*np.sum(np.abs(c)) for c in coefficients]
        work = sum(n*n*m for n, m in zip(self.norms, sizes))
        delta = sum((2*n+e)*e*m for n, e, m in
                    zip(self.norms, self.corrections, sizes)) + 32*p*EPS*work
        upper = mass*guard + delta
        lower = (inner - 8*h.size*EPS*mass*maximum - delta*maximum)/upper - error
        if lower <= radius + max(1e-8*maximum, error):
            return None
        return dict(certificate="symmetric_empirical_affine_farkas", certified=True,
                    lower_radius=float(lower), lower_ratio=float(lower/radius),
                    lambda_value=float(radius), target_max_error=float(error),
                    kernel_correction_l1=float(delta), witness_l1_upper=float(upper),
                    iterations=iteration)

    def search(self, target, radius, error, steps):
        # A slightly interior box reveals easily feasible folds quickly.
        # The exclusion still uses a strict witness for the original radius.
        interior = .997*radius
        last = np.clip(target, -interior, interior)
        trial = last
        for i in range(1, steps+1):
            h, c0, c1 = self.project(target-trial)
            if i == 1 or i % 6 == 0:
                proof = self.certificate(h, (c0, c1), target, error, radius, i)
                if proof is not None:
                    return proof
            possible = trial+h
            if np.max(np.abs(possible)) < radius*(1.-1e-7):
                return None
            current = np.clip(possible, -interior, interior)
            trial = current + (i-1.)/(i+2.)*(current-last)
            last = current
        return None


def _target_error(groups, scatters, moments, family, settings):
    factors = [_class_rows(g, family, a, settings, m)[0]
               for g, a, m in zip(groups, scatters, moments)]
    diagnostics = []
    if family == "huber":
        from correlated200.huber_center_bound import bound
        diagnostics = [bound(g, m) for g, m in zip(groups, moments)]
        error = sum(v["scatter_error"] for v in diagnostics)
    else:
        error = sum(64*(len(g)+4)*EPS*max(1., np.abs(g).max()**2) for g in groups)
    hashes = [hashlib.sha256(np.ascontiguousarray(f).tobytes()).hexdigest()
              for f in factors]
    return error, diagnostics, hashes


def _next_retry(state, settings, done):
    """Give a stalled matrix fit a longer witness search on its actual fold."""
    attempts = state.setdefault("matrix_witness_searches", {})
    for tag, entry in sorted(state.get("retries", {}).items(),
                             key=lambda item: -item[1]["iterations"]):
        fold, index = entry["tag"]
        ratio = settings["rho_D"][index]
        if fold >= 5 or ratio in done or ratio > .2:
            continue
        steps = 0
        for iterations, budget in ((6000, 720), (30000, 2400), (100000, 8000)):
            if entry["iterations"] >= iterations:
                steps = budget
        if steps > attempts.get(tag, 0):
            attempts[tag] = steps
            return fold, ratio, steps, entry
    return None


def _substantial_violation(entry, a, b, ratio, maximum):
    # Only select a fold for extra work here. Exclusion always needs an
    # independent witness reconstructed from the original observations below.
    from correlated200.direct_run import _decode
    n = len(a)
    x = _decode(entry["point"], (2,n,n))[0]
    s = (np.diag(a)*np.diag(b))**(-.25)
    weights = np.outer(s,s)
    sym = .5*(x+x.T)
    step = .5 if ratio <= .051 else .16
    primal = (np.sign(sym)*np.maximum(abs(sym)-(step*weights).astype(x.dtype),0.))*weights
    image = (a@primal)@b
    residual = np.max(np.abs(.5*(image+image.T)-(a-b)))
    return residual > 1.001*ratio*maximum


def apply_proof(job, state, catalogues, splits, settings, module):
    family = job[2]
    ratios = [d for d in settings["rho_D"] if 0 < d <= .2]
    done = {v["rho_D"] for v in state.get("D_infeasible", [])}
    if state.get("matrix_proof_pass") == 1:
        retry = _next_retry(state, settings, done)
        if retry is None:
            return
        fold, ratio, steps, entry = retry
        work = [(fold, (ratio,), steps, entry)]
    else:
        work = [(fold, ratios, 144, None) for fold in range(len(splits))]
    for fold, current_ratios, steps, entry in work:
        if all(d in done for d in ratios):
            break
        x, y, _, _ = splits[fold]
        moments = module._entry(x, y, settings)["groups"]
        a, b = [g[family] for g in moments]
        target = a-b
        maximum = float(np.max(np.abs(target)))
        if maximum == 0:
            continue
        if entry is not None and not _substantial_violation(entry, a, b, current_ratios[0], maximum):
            continue
        groups = [x[y == k] for k in (0, 1)]
        try:
            error, checks, hashes = _target_error(groups, (a,b), moments, family, settings)
            projection = AffineNullProjection(groups)
        except ArithmeticError:
            continue
        error += 4*EPS*maximum
        for d in current_ratios:
            if d in done:
                continue
            radius = d*maximum
            proof = projection.search(target, radius, error, steps=steps)
            if proof is None:
                continue
            proof.update(spatial_median_bounds=checks, factor_sha256=hashes)
            # A strict lower bound at one level also excludes every weaker
            # level. Each archived certificate records its own tested radius.
            for other in ratios:
                r = other*maximum
                if other in done or proof["lower_radius"] <= r + max(error, 1e-8*maximum):
                    continue
                witness = dict(proof, lambda_value=r, lower_ratio=proof["lower_radius"]/r)
                state.setdefault("D_infeasible", []).append(
                    dict(fold=fold, rho_D=other, radius=r, proof=witness))
                for method, candidates in catalogues.items():
                    excluded = state["invalid"].setdefault(method, {})
                    for candidate in candidates:
                        if candidate.rho_d == other:
                            excluded[candidate.candidate_id] = [fold, "D_infeasible_Farkas"]
                done.add(other)
    state["matrix_proof_pass"] = 1
