"""DA-QDA on singular pooled class scatters, using the unchanged tuning grid."""
import warnings

import numpy as np
from scipy import linalg, optimize, sparse

from correlated200.da_path import HybridDTrace, fit_cv as original_fit
from real_concrete22.da_adapter import NullDirections, solve_linear


class LinearSolver:
    """Check the class-centered null space for a downhill ray before solving."""
    def __init__(self, x, y):
        self.groups = [x[y == k] for k in (0, 1)]
        self.basis = None
        self.direction = None

    def _witness(self):
        groups = self.groups
        # Differences of scaled observations are exact row-space generators
        # up to the subtraction errors included in NullDirections.lower_bound.
        scale = 2.**np.ceil(np.log2(max(1., 4*max(np.max(abs(g)) for g in groups))))
        rows = [g[:-1]/scale-g[-1]/scale for g in groups]
        p = groups[0].shape[1]
        self.basis = NullDirections(np.vstack([*rows, np.zeros((1,p))]))
        if not self.basis.rank_ok:
            return
        # For all quadratic candidates, gamma differs from 4*(mu0-mu1)
        # by a vector in the centered row space. Any maximizing null ray is
        # therefore shared. Recheck its bound against each actual gamma.
        target = groups[0].mean(axis=0)-groups[1].mean(axis=0)
        rank = self.basis.basis.shape[1]
        if rank == p:
            return
        null = linalg.qr(self.basis.basis, mode="full", check_finite=False)[0][:,rank:]
        cost = np.r_[-(target@null), np.zeros(p)]
        eye = sparse.eye(p,format="csc")
        u = sparse.csc_matrix(null)
        inequalities = sparse.bmat([[u,-eye],[-u,-eye],
                                     [None,sparse.csc_matrix(np.ones((1,p)))]],format="csc")
        # max <target,Uv> subject to |Uv| <= t, sum(t) <= 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optimize.OptimizeWarning)
            lp = optimize.linprog(cost,A_ub=inequalities,b_ub=np.r_[np.zeros(2*p),1.],
                                  bounds=[(None,None)]*(p-rank)+[(0.,None)]*p,
                                  method="highs-ds",options={"threads":1})
        if lp.success:
            self.direction = null@lp.x[:p-rank]

    def __call__(self, scatter, gamma, penalty, **kwargs):
        maximum = float(np.max(np.abs(gamma)))
        if maximum and penalty < .4*maximum:
            if self.basis is None:
                self._witness()
            if self.direction is not None:
                scale = 2.**np.ceil(np.log2(max(1.,maximum)))
                lower = scale*self.basis.lower_bound(self.direction,gamma/scale)
                if lower > penalty+1.e-8*max(1.,maximum):
                    return None,dict(converged=False,reason="certified_linear_recession",lower=float(lower))
        return solve_linear(scatter,gamma,penalty,**kwargs)


def fit_cv(module,methods,x,y,folds,seed,cfg):
    return original_fit(module,methods,x,y,folds,seed,cfg,linear_factory=LinearSolver,
                        quadratic_factory=RankDTrace)


class RankDTrace(HybridDTrace):
    def solve(self,penalty):
        if penalty>=.18*self.maximum:
            result,diag=self.quadratic.solve(penalty)
            if result is not None:
                self.z=result.copy()
                self.dual=(self.c-self.s0@result@self.s1)/self.rho
                return result,diag
            if diag.get("reason")=="large_dense_working_set":
                from correlated400.da_dual import solve
                result,diag=solve(self.s0,self.s1,self.c,penalty,self.tol,
                                  initial=self.z,seconds=3600.)
                if result is not None:
                    self.z=result.copy()
                    self.dual=(self.c-self.s0@result@self.s1)/self.rho
                    return result,diag
        return super().solve(penalty)
