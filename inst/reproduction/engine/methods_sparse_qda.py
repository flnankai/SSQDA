# SPDX-License-Identifier: GPL-2.0-or-later
# DAP update attribution: Irina Gaynanova, July 2017, irinagain/DAP.
# DAP author package: Tianying Wang and Irina Gaynanova, GPL (>=2).
# This combined Python module is distributed under GPL-2.0-or-later;
# see sources_sparse/dap_core/COPYING and README.txt for provenance.
"""Faithful statistical objectives for DA-QDA, Li--Shao SQDA, and DAP.

Common interface: fit_path(X, y, method, seed, config=None, selected_id=None).
Labels are 0/1. No true parameters, support, or test observations enter fitting.

DA-QDA is a Python implementation of Jiang, Wang & Leng (JMLR 2018),
equations (2), (8), and the empirical intercept minimization in Section 3.4.
SQDA is Li & Shao (Statistica Sinica 2015), equations (2.3), (3.4)--(3.6),
with the exact two-stage covariance thresholding. Its external fivefold grid
replaces the paper's LOOCV bisection, as explicitly recorded in the registry.
DAP follows Gaynanova & Wang (JMVA 2019), equation (6), and their author
package irinagain/DAP. It uses the unmodified, reviewed GPL>=2 author C core
when available and an equivalent Python block-descent implementation otherwise.
Author source and provenance are in sources_sparse/ and sparse_qda_sources.json.

Numerical failures are returned explicitly. No failure is replaced by a
different statistical method, a diagonal approximation, or a zero solution.
"""
from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg

METHODS = ['DA-QDA', 'SQDA', 'DAP']
ROOT = Path(__file__).resolve().parent

# These grids were set before any benchmark performance was examined.
DA_D_RATIOS = tuple(float(v) for v in np.geomspace(1.0, .05, 10))
DA_LINEAR_RATIOS = tuple(float(v) for v in np.geomspace(1.0, .05, 6))
SQDA_FRACTIONS = (1.0, .75, .5, .25, 0.0)
DAP_RATIOS = tuple(float(v) for v in np.geomspace(1.0, .1, 50))


def _inputs(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError('X must be n by p and y must have length n')
    if not np.all(np.isfinite(X)) or not np.all(np.isin(y, [0, 1])):
        raise ValueError('Finite X and integer 0/1 labels are required')
    if min(np.count_nonzero(y == 0), np.count_nonzero(y == 1)) < 3:
        raise ValueError('At least three observations per class are required')
    return X, y.astype(np.int64)


def _means_covariances(X: np.ndarray, y: np.ndarray):
    groups = [X[y == k] for k in (0, 1)]
    means = [g.mean(axis=0) for g in groups]
    centered = [g-m for g, m in zip(groups, means)]
    covariances = [z.T@z/len(z) for z in centered]  # MLE, as both papers specify.
    return groups, means, covariances


def _soft(x, threshold):
    return np.sign(x)*np.maximum(np.abs(x)-threshold, 0.0)


def _lasso_kkt(gradient, coefficients, penalty):
    nonzero = coefficients != 0.0
    violation = np.maximum(np.abs(gradient)-penalty, 0.0)
    violation[nonzero] = np.abs(gradient[nonzero]+penalty*np.sign(coefficients[nonzero]))
    return float(np.max(violation, initial=0.0))


@dataclass
class ConstantModel:
    label: int
    p: int

    def predict(self, Xnew):
        Xnew = np.asarray(Xnew, dtype=float)
        if Xnew.ndim != 2 or Xnew.shape[1] != self.p:
            raise ValueError('Prediction dimensions differ from training data')
        return np.full(len(Xnew), self.label, dtype=np.int64)


@dataclass
class QuadraticScoreModel:
    center: np.ndarray
    quadratic: np.ndarray
    linear: np.ndarray
    threshold: float
    class1_on_tie: bool = False

    def __post_init__(self):
        self.active = np.flatnonzero(np.any(self.quadratic != 0.0, axis=1))
        self.small_quadratic = (self.quadratic if len(self.active) == len(self.center)
                                else self.quadratic[np.ix_(self.active, self.active)])

    def decision_function(self, Xnew):
        Xnew = np.asarray(Xnew, dtype=float)
        if Xnew.ndim != 2 or Xnew.shape[1] != len(self.center):
            raise ValueError('Prediction dimensions differ from training data')
        z = Xnew-self.center
        if len(self.active):
            active_z = z if len(self.active) == z.shape[1] else z[:, self.active]
            score = np.einsum('ij,ij->i', active_z@self.small_quadratic, active_z)
        else:
            score = np.zeros(len(z))
        return score+z@self.linear-self.threshold

    def predict(self, Xnew):
        # Positive score is class 1 in the papers, encoded as label 0 here.
        score = self.decision_function(Xnew)
        return (score < 0.0 if self.class1_on_tie else score <= 0.0).astype(np.int64)


@dataclass
class ProjectedQDAModel:
    center: np.ndarray
    projection: np.ndarray
    means: tuple[np.ndarray, np.ndarray]
    precisions: tuple[np.ndarray, np.ndarray]
    logdets: tuple[float, float]
    logpriors: tuple[float, float]
    tie_label: int = 0

    def predict(self, Xnew):
        Xnew = np.asarray(Xnew, dtype=float)
        if Xnew.ndim != 2 or Xnew.shape[1] != len(self.center):
            raise ValueError('Prediction dimensions differ from training data')
        z = (Xnew-self.center)@self.projection
        logpost = []
        for k in (0, 1):
            d = z-self.means[k]
            q = np.einsum('ij,ij->i', d@self.precisions[k], d)
            logpost.append(-.5*(q+self.logdets[k])+self.logpriors[k])
        if self.tie_label == 1:
            return (logpost[0] <= logpost[1]).astype(np.int64)
        return (logpost[0] < logpost[1]).astype(np.int64)


def _record(cid, params, status, model=None, diagnostics=None):
    return dict(candidate_id=cid, params=params, status=status, model=model,
                diagnostics={} if diagnostics is None else diagnostics)


class DTraceADMM:
    """Original nonsymmetric DA-QDA objective, with reusable eigendecompositions.

    Minimize 0.5 tr(B' S0 B S1)-tr(B(S0-S1))+lambda*|B|_1.
    Symmetrization is performed only AFTER solving this objective, as in (2).
    A residual-balanced rho changes only the numerical solver, not the estimator.
    """
    def __init__(self, S0, S1, tol=1e-5, maxiter=3000):
        self.S0, self.S1 = S0, S1
        self.C = S0-S1
        self.p = len(S0)
        self.tol, self.maxiter = float(tol), int(maxiter)
        self.d0, self.U0 = linalg.eigh(S0, check_finite=False)
        self.d1, self.U1 = linalg.eigh(S1, check_finite=False)
        # Sample covariance is PSD; clip only eigensolver roundoff at zero.
        if min(self.d0.min(), self.d1.min()) < -1e-8*max(1, self.d0.max(), self.d1.max()):
            raise ArithmeticError('A sample covariance has a genuinely negative eigenvalue')
        self.d0 = np.maximum(self.d0, 0.0)
        self.d1 = np.maximum(self.d1, 0.0)
        self.curvatures = np.outer(self.d0, self.d1)
        self.rho = max(float(np.median(np.diag(S0))*np.median(np.diag(S1))), 1e-6)
        self.Z = np.zeros_like(S0)
        self.dual = np.zeros_like(S0)

    def solve(self, penalty):
        penalty = float(penalty)
        cmax = float(np.max(np.abs(self.C)))
        tolerance = self.tol*max(1.0, cmax, penalty)
        if penalty >= cmax:
            self.Z.fill(0.0)
            self.dual = self.C/self.rho
            return self.Z.copy(), dict(converged=True, iterations=0, kkt_max=0.0,
                                       tolerance=tolerance, objective=0.0, rho=self.rho,
                                       primal_max=0.0, dual_max=0.0)
        Z = self.Z.copy()
        dual = self.dual.copy()
        rho = self.rho
        inverse = 1.0/(self.curvatures+rho)
        kkt = np.inf
        primal_max = dual_max = np.inf
        for iteration in range(1, self.maxiter+1):
            A = self.C+rho*(Z-dual)
            B = self.U0@((self.U0.T@A@self.U1)*inverse)@self.U1.T
            Z_old = Z
            Z = _soft(B+dual, penalty/rho)
            residual = B-Z
            dual += residual
            primal_max = float(np.max(np.abs(residual)))
            dual_max = float(rho*np.max(np.abs(Z-Z_old)))
            if not np.all(np.isfinite(Z)) or np.max(np.abs(Z)) > 1e8:
                return None, dict(converged=False, iterations=iteration,
                                  reason='divergence_or_possibly_unbounded_objective')
            if (max(primal_max, dual_max) <= tolerance*.15 or iteration == self.maxiter):
                gradient = self.S0@Z@self.S1-self.C
                kkt = _lasso_kkt(gradient, Z, penalty)
                if kkt <= tolerance:
                    objective = float(.5*np.sum(Z*(gradient+self.C))
                                      -np.sum(self.C*Z)+penalty*np.abs(Z).sum())
                    self.Z, self.dual, self.rho = Z, dual, rho
                    return Z.copy(), dict(converged=True, iterations=iteration,
                                          kkt_max=kkt, tolerance=tolerance,
                                          objective=objective, rho=rho,
                                          primal_max=primal_max, dual_max=dual_max)
            if iteration % 25 == 0:
                primal_norm = float(linalg.norm(residual))
                dual_norm = float(rho*linalg.norm(Z-Z_old))
                new_rho = rho
                if primal_norm > 10*dual_norm and rho < 1e6:
                    new_rho = 2*rho
                elif dual_norm > 10*primal_norm and rho > 1e-8:
                    new_rho = .5*rho
                if new_rho != rho:
                    dual *= rho/new_rho
                    rho = new_rho
                    inverse = 1.0/(self.curvatures+rho)
        # A failed iterate is not installed as a warm-start solution.
        return None, dict(converged=False, iterations=self.maxiter,
                          kkt_max=float(kkt), tolerance=tolerance, rho=rho,
                          primal_max=primal_max, dual_max=dual_max,
                          reason='maximum_iterations_without_kkt_convergence')


def solve_quadratic_lasso(S, gamma, penalty, initial=None, tol=1e-6, maxiter=10000):
    """Coordinate descent for equation (8), with a checked KKT stopping rule."""
    p = len(gamma)
    tolerance = float(tol)*max(1.0, float(np.max(np.abs(gamma))), penalty)
    if penalty >= np.max(np.abs(gamma)):
        return np.zeros(p), dict(converged=True, iterations=0, kkt_max=0.0,
                                 tolerance=tolerance, objective=0.0)
    diagonal = np.diag(S)
    if np.any(diagonal <= 0):
        return None, dict(converged=False, reason='nonpositive_coordinate_curvature')
    beta = np.zeros(p) if initial is None else initial.copy()
    residual = gamma-S@beta
    for iteration in range(1, int(maxiter)+1):
        largest_change = 0.0
        for j in range(p):
            value = float(_soft(residual[j]+diagonal[j]*beta[j], penalty)/diagonal[j])
            change = value-beta[j]
            if change != 0.0:
                beta[j] = value
                residual -= S[:, j]*change
                largest_change = max(largest_change, abs(change))
        if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 1e8:
            return None, dict(converged=False, iterations=iteration,
                              reason='divergence_or_possibly_unbounded_objective')
        if largest_change <= tolerance or iteration % 25 == 0 or iteration == maxiter:
            # Refresh the residual to avoid accumulating arithmetic drift.
            residual = gamma-S@beta
            kkt = _lasso_kkt(-residual, beta, penalty)
            if kkt <= tolerance:
                objective = float(.5*beta@(S@beta)-gamma@beta+penalty*np.abs(beta).sum())
                return beta, dict(converged=True, iterations=iteration,
                                  kkt_max=kkt, tolerance=tolerance, objective=objective)
    return None, dict(converged=False, iterations=int(maxiter), kkt_max=float(kkt),
                      tolerance=tolerance, reason='maximum_iterations_without_kkt_convergence')


def empirical_intercept(scores, y):
    """Exact empirical 0--1 minimizer from DA-QDA Section 3.4; ties stay intact.

    Predict 0 when score>threshold, else 1. Among equally good thresholds,
    choose the smallest absolute threshold and then the smaller threshold.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind='stable')
    sorted_scores, sorted_y = scores[order], np.asarray(y)[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0.0)+1, len(scores)]
    cumulative0 = np.cumsum(sorted_y == 0)
    cumulative1 = np.cumsum(sorted_y == 1)
    n1 = int(np.count_nonzero(sorted_y == 1))
    errors = np.r_[n1, cumulative0[ends-1]+n1-cumulative1[ends-1]]
    thresholds = [float(np.nextafter(sorted_scores[0], -np.inf))]
    for end in ends:
        if end == len(scores):
            thresholds.append(float(sorted_scores[-1]))
        else:
            thresholds.append(float(sorted_scores[end-1]+.5*(sorted_scores[end]-sorted_scores[end-1])))
    best_error = int(np.min(errors))
    choices = np.flatnonzero(errors == best_error)
    chosen = min(choices, key=lambda j: (abs(thresholds[j]), thresholds[j]))
    return thresholds[chosen], best_error


def _fit_da_path(X, y, config, selected_id):
    _, means, covs = _means_covariances(X, y)
    S0, S1 = covs
    difference = S0-S1
    mean_difference = means[0]-means[1]
    center = .5*(means[0]+means[1])
    z = X-center
    dratios = tuple(config.get('da_d_ratios', DA_D_RATIOS))
    lratios = tuple(config.get('da_linear_ratios', DA_LINEAR_RATIOS))
    ids = [f'da_d{i:02d}_l{j:02d}' for i in range(len(dratios)) for j in range(len(lratios))]
    if selected_id is not None and selected_id not in ids:
        raise ValueError(f'Unknown DA-QDA candidate {selected_id}')
    solver = DTraceADMM(S0, S1, tol=config.get('da_d_tol', 1e-5),
                       maxiter=config.get('da_d_maxiter', 3000))
    lambda_max = float(np.max(np.abs(difference)))
    result = []
    for i, ratio in enumerate(dratios):
        requested = [j for j in range(len(lratios)) if selected_id in (None, f'da_d{i:02d}_l{j:02d}')]
        # Final refits follow the preceding D path for the same warm-start accuracy.
        if selected_id is not None and i > int(selected_id.split('_')[1][1:]):
            break
        penalty = float(ratio)*lambda_max
        unsymmetric, d_diagnostics = solver.solve(penalty)
        D = None if unsymmetric is None else .5*(unsymmetric+unsymmetric.T)
        if D is None:
            for j in requested:
                params = dict(d_ratio=float(ratio), linear_ratio=float(lratios[j]),
                              d_lambda=penalty, d_lambda_max=lambda_max)
                result.append(_record(f'da_d{i:02d}_l{j:02d}', params, 'd_solver_not_converged',
                                      diagnostics={'d_solver': d_diagnostics}))
            continue
        if not requested:
            continue
        gamma = 4*mean_difference+difference@D@mean_difference
        linear_max = float(np.max(np.abs(gamma)))
        quadratic_scores = np.einsum('ij,ij->i', z@D, z)
        initial = None
        for j, linear_ratio in enumerate(lratios):
            if selected_id is not None and j > requested[0]:
                break
            linear_penalty = float(linear_ratio)*linear_max
            beta, beta_diagnostics = solve_quadratic_lasso(
                S0+S1, gamma, linear_penalty, initial=initial,
                tol=config.get('da_linear_tol', 1e-6),
                maxiter=config.get('da_linear_maxiter', 10000))
            if beta is not None:
                initial = beta
            if j not in requested:
                continue
            cid = f'da_d{i:02d}_l{j:02d}'
            params = dict(d_ratio=float(ratio), linear_ratio=float(linear_ratio),
                          d_lambda=penalty, d_lambda_max=lambda_max,
                          linear_lambda=linear_penalty, linear_lambda_max=linear_max)
            diagnostics = dict(d_solver=d_diagnostics, linear_solver=beta_diagnostics,
                               quadratic_entry_nnz=int(np.count_nonzero(D)),
                               quadratic_active_variables=int(np.count_nonzero(np.any(D != 0.0, axis=1))))
            if beta is None:
                result.append(_record(cid, params, 'linear_solver_not_converged', diagnostics=diagnostics))
                continue
            threshold, errors = empirical_intercept(quadratic_scores+z@beta, y)
            diagnostics.update(linear_nnz=int(np.count_nonzero(beta)),
                               intercept=-threshold, training_intercept_errors=errors,
                               covariance_divisor='class_n', symmetrized_after_optimization=True)
            model = QuadraticScoreModel(center, D, beta, threshold)
            result.append(_record(cid, params, 'ok', model, diagnostics))
    return result


def _threshold_covariance_pair(S0, S1, n0, n1, difference_threshold, offdiag_threshold):
    pool = (n0*S0+n1*S1)/(n0+n1)
    same = np.abs(S0-S1) <= difference_threshold
    matrices = []
    for S in (S0, S1):
        T = np.where(same, pool, S)
        kill = np.abs(T) <= offdiag_threshold
        np.fill_diagonal(kill, False)
        T[kill] = 0.0
        matrices.append(T)
    return tuple(matrices)


def _sqda_precision(S, rho, singular_tol=1e-10):
    """Use the paper's one-time rho I only for numerically singular PSD S.

    Hard-thresholded indefinite matrices are invalid covariance candidates.
    They are not silently projected or repaired into a different estimator.
    """
    applied = 0.0
    try:
        C = linalg.cholesky(S, lower=True, check_finite=False)
    except linalg.LinAlgError:
        smallest = float(linalg.eigh(S, eigvals_only=True, subset_by_index=[0, 0], check_finite=False)[0])
        scale = max(float(np.max(np.diag(S))), 1.0)
        if smallest < -singular_tol*scale:
            return None, None, dict(reason='indefinite_threshold_covariance',
                                    minimum_eigenvalue=smallest, ridge_added=0.0)
        repaired = S+rho*np.eye(len(S))
        try:
            C = linalg.cholesky(repaired, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return None, None, dict(reason='singular_after_paper_ridge',
                                    minimum_eigenvalue=smallest, ridge_added=rho)
        applied = rho
    precision = linalg.cho_solve((C, True), np.eye(len(S)), check_finite=False)
    precision = .5*(precision+precision.T)
    logdet = float(2*np.log(np.diag(C)).sum())
    return precision, logdet, dict(ridge_added=applied)


def _fit_sqda_path(X, y, config, selected_id):
    groups, means, covs = _means_covariances(X, y)
    S0, S1 = covs
    p = X.shape[1]
    mean_difference = means[1]-means[0]
    H0 = float(np.max(np.abs(mean_difference)))
    H1 = float(np.max(np.abs(S1-S0)))
    offdiag = ~np.eye(p, dtype=bool)
    H2 = float(max(np.max(np.abs(S0[offdiag]), initial=0), np.max(np.abs(S1[offdiag]), initial=0)))
    fractions = tuple(config.get('sqda_fractions', SQDA_FRACTIONS))
    ids = [f'ls_df{i:02d}_co{j:02d}_md{k:02d}' for i in range(len(fractions))
           for j in range(len(fractions)) for k in range(len(fractions))]
    if selected_id is not None and selected_id not in ids:
        raise ValueError(f'Unknown SQDA candidate {selected_id}')
    rho = float(np.sqrt(np.log(max(p, 2))/len(X)))
    result = []
    for i, fdifference in enumerate(fractions):
        for j, foffdiag in enumerate(fractions):
            requested = [k for k in range(len(fractions))
                         if selected_id in (None, f'ls_df{i:02d}_co{j:02d}_md{k:02d}')]
            if not requested:
                continue
            T0, T1 = _threshold_covariance_pair(S0, S1, len(groups[0]), len(groups[1]),
                                                fdifference*H1, foffdiag*H2)
            P0, ld0, dg0 = _sqda_precision(T0, rho)
            P1, ld1, dg1 = _sqda_precision(T1, rho)
            diagnostics = dict(covariance0=dg0, covariance1=dg1,
                               covariance_divisor='class_n',
                               covariance_difference_entry_nnz=int(np.count_nonzero(T1-T0)),
                               covariance0_offdiag_nnz=int(np.count_nonzero(T0[offdiag])),
                               covariance1_offdiag_nnz=int(np.count_nonzero(T1[offdiag])))
            D = None if P0 is None or P1 is None else P1-P0
            for k in requested:
                fmean = fractions[k]
                cid = f'ls_df{i:02d}_co{j:02d}_md{k:02d}'
                params = dict(mean_fraction=float(fmean), difference_fraction=float(fdifference),
                              offdiag_fraction=float(foffdiag), mean_threshold=fmean*H0,
                              difference_threshold=fdifference*H1, offdiag_threshold=foffdiag*H2)
                if D is None:
                    result.append(_record(cid, params, 'nonpositive_threshold_covariance',
                                          diagnostics=diagnostics.copy()))
                    continue
                delta = mean_difference*(np.abs(mean_difference) > fmean*H0)
                linear = -2*(P1@delta)
                constant = float(delta@(P1@delta)+ld1-ld0)
                dg = {**diagnostics, 'thresholded_mean_difference_nnz': int(np.count_nonzero(delta)),
                      'quadratic_entry_nnz': int(np.count_nonzero(D)),
                      'equal_class_priors': True}
                model = QuadraticScoreModel(means[0], D, linear, -constant,
                                            class1_on_tie=True)  # Strict '<0' in (2.3).
                result.append(_record(cid, params, 'ok', model, dg))
    return result


_DAP_LIBRARY = None
_DAP_BACKEND_NOTE = 'not_initialized'


def _get_dap_author_solver():
    global _DAP_LIBRARY, _DAP_BACKEND_NOTE
    if _DAP_LIBRARY is False:
        return None
    if _DAP_LIBRARY is None:
        suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
        library_path = ROOT/'sources_sparse'/'dap_core'/('dap_author_core'+suffix)
        if not library_path.is_file():
            _DAP_LIBRARY = False
            _DAP_BACKEND_NOTE = 'compiled_author_core_missing; using_verified_same_objective_python_updates'
            return None
        try:
            _DAP_LIBRARY = ctypes.CDLL(str(library_path))
        except OSError as exc:
            _DAP_LIBRARY = False
            _DAP_BACKEND_NOTE = 'compiled_author_core_unloadable; using_verified_python_updates: '+str(exc)
            return None
        _DAP_BACKEND_NOTE = 'author_core_loaded_from_'+library_path.name
        _DAP_LIBRARY.solveProj_withS.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        _DAP_LIBRARY.solveProj_withS.restype = None
    return _DAP_LIBRARY.solveProj_withS


def dap_block_descent_python(X0, X1, penalty, initial=None, eps=1e-6, maxiter=10000):
    """Independent Python translation of author block updates for validation/fallback.

    Attribution: Irina Gaynanova, July 2017, irinagain/DAP, GPL >=2.
    """
    p = X0.shape[1]
    V = np.zeros((p, 2), order='F') if initial is None else np.array(initial, order='F', copy=True)
    residual0 = np.ones(len(X0))-X0@V[:, 0]
    residual1 = -np.ones(len(X1))-X1@V[:, 1]
    for iteration in range(1, int(maxiter)+1):
        error = 0.0
        for j in range(p):
            t = np.array([X0[:, j]@residual0/len(X0)+V[j, 0],
                          X1[:, j]@residual1/len(X1)+V[j, 1]])
            norm = float(linalg.norm(t))
            old = V[j].copy()
            V[j] = 0.0 if norm <= penalty else (1-penalty/norm)*t
            residual0 += (old[0]-V[j, 0])*X0[:, j]
            residual1 += (old[1]-V[j, 1])*X1[:, j]
            error = max(error, float(np.max(np.abs(old-V[j]))))
        if error <= eps:
            break
    return V, iteration


def _dap_kkt(X0, X1, V, penalty):
    gradient = np.column_stack((X0.T@(X0@V[:, 0]-1)/len(X0),
                                X1.T@(X1@V[:, 1]+1)/len(X1)))
    rownorm = np.sqrt(np.sum(V*V, axis=1))
    active = rownorm > 0
    violation = np.maximum(linalg.norm(gradient, axis=1)-penalty, 0.0)
    violation[active] = linalg.norm(gradient[active]+penalty*V[active]/rownorm[active, None], axis=1)
    return float(np.max(violation)), int(np.count_nonzero(active))


def solve_dap(X0, X1, penalty, initial=None, eps=1e-6, maxiter=10000,
              use_author_core=True, kkt_tol=1e-5):
    X0, X1 = np.asfortranarray(X0), np.asfortranarray(X1)
    p = X0.shape[1]
    V = np.zeros((p, 2), order='F') if initial is None else np.array(initial, order='F', copy=True)
    core = _get_dap_author_solver() if use_author_core else None
    total_iterations = 0
    for refinement in range(3):
        current_eps = eps*(.1**refinement)
        if core is None:
            V, iterations = dap_block_descent_python(X0, X1, penalty, V, current_eps, maxiter)
        else:
            n0_c, n1_c, p_c = ctypes.c_int(len(X0)), ctypes.c_int(len(X1)), ctypes.c_int(p)
            penalty_c, eps_c = ctypes.c_double(penalty), ctypes.c_double(current_eps)
            maxiter_c, iterations_c = ctypes.c_int(maxiter), ctypes.c_int(0)
            core(X0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                 X1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                 V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                 ctypes.byref(penalty_c), ctypes.byref(p_c), ctypes.byref(n0_c), ctypes.byref(n1_c),
                 ctypes.byref(eps_c), ctypes.byref(maxiter_c), ctypes.byref(iterations_c))
            iterations = iterations_c.value
        total_iterations += iterations
        kkt, support = _dap_kkt(X0, X1, V, penalty)
        if kkt <= kkt_tol and iterations < maxiter:
            return V, dict(converged=True, iterations=total_iterations, kkt_max=kkt,
                           kkt_tolerance=kkt_tol, feature_count=support,
                           backend='unmodified_author_C' if core is not None else 'python_equivalent_updates',
                           backend_note=_DAP_BACKEND_NOTE if use_author_core else 'python_explicitly_requested')
    return None, dict(converged=False, iterations=total_iterations, kkt_max=kkt,
                       kkt_tolerance=kkt_tol,
                       reason='maximum_iterations_or_kkt_not_satisfied',
                       backend='unmodified_author_C' if core is not None else 'python_equivalent_updates',
                       backend_note=_DAP_BACKEND_NOTE if use_author_core else 'python_explicitly_requested')


def _dap_standardize(X, y):
    center = X.mean(axis=0)
    centered = X-center
    groups = [centered[y == k] for k in (0, 1)]
    scales = [np.sqrt(np.mean(g*g, axis=0)) for g in groups]
    if any(np.any(s <= 0) for s in scales):
        raise ArithmeticError('DAP author standardization is undefined for zero-scale columns')
    return center, centered, [g/s for g, s in zip(groups, scales)], scales


def _fit_projected_qda(X, y, center, projection, equal_priors=False):
    singular_values = linalg.svdvals(projection, check_finite=False)
    rank_one = len(singular_values) == 1 or singular_values.min() < 1e-6
    # Match the author's rank-one branch: use column ONE, not a different SVD rule.
    V = projection[:, :1] if rank_one else projection
    z = (X-center)@V
    means, precisions, logdets, logpriors = [], [], [], []
    for k in (0, 1):
        z_k = z[y == k]
        mean = z_k.mean(axis=0)
        residual = z_k-mean
        covariance = residual.T@residual/(len(z_k)-1)  # MASS::qda moment and stats::var.
        try:
            L = linalg.cholesky(covariance, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return None, dict(reason='singular_projected_class_covariance',
                              class_label=k, projection_dimension=V.shape[1])
        means.append(mean)
        precisions.append(linalg.cho_solve((L, True), np.eye(V.shape[1]), check_finite=False))
        logdets.append(float(2*np.log(np.diag(L)).sum()))
        logpriors.append(float(np.log(.5 if equal_priors else len(z_k)/len(X))))
    model = ProjectedQDAModel(center, V, tuple(means), tuple(precisions),
                             tuple(logdets), tuple(logpriors), tie_label=1 if rank_one else 0)
    return model, dict(projection_dimension=V.shape[1],
                       projection_singular_values=singular_values.tolist(),
                       covariance_divisor='class_n_minus_1',
                       equal_class_priors=bool(equal_priors))


def _fit_dap_path(X, y, config, selected_id):
    center, _, standardized, scales = _dap_standardize(X, y)
    X0, X1 = standardized
    ratios = tuple(config.get('dap_ratios', DAP_RATIOS))
    ids = [f'dap_l{i:02d}' for i in range(len(ratios))]
    if selected_id is not None and selected_id not in ids:
        raise ValueError(f'Unknown DAP candidate {selected_id}')
    lambda_max = float(np.max(np.sqrt(X0.mean(axis=0)**2+X1.mean(axis=0)**2)))
    initial = None
    result = []
    for i, ratio in enumerate(ratios):
        if selected_id is not None and i > int(selected_id[5:]):
            break
        penalty = float(ratio)*lambda_max
        V, diagnostics = solve_dap(
            X0, X1, penalty, initial=initial, eps=config.get('dap_eps', 1e-6),
            maxiter=config.get('dap_maxiter', 10000),
            use_author_core=config.get('dap_use_author_core', True),
            kkt_tol=config.get('dap_kkt_tol', 1e-5))
        if V is not None:
            initial = V
        if selected_id not in (None, ids[i]):
            continue
        params = dict(lambda_ratio=float(ratio), lambda_value=penalty, lambda_max=lambda_max)
        if V is None:
            result.append(_record(ids[i], params, 'dap_solver_not_converged', diagnostics=diagnostics))
            continue
        if np.count_nonzero(V) == 0:
            # Author apply_DAP reports risk 0.5 and no labels for an empty model.
            # Complete its prediction API by a deterministic majority-class tie rule.
            label = int(np.count_nonzero(y == 1) > np.count_nonzero(y == 0))
            model = ConstantModel(label, X.shape[1])
            diagnostics.update(projection_dimension=0, empty_projection=True,
                               empty_model_rule='training_majority_constant; ties_label0')
        else:
            projection = np.column_stack((V[:, 0]/scales[0], V[:, 1]/scales[1]))
            model, qda_diagnostics = _fit_projected_qda(
                X, y, center, projection, equal_priors=config.get('dap_equal_priors', False))
            diagnostics.update(qda_diagnostics)
            if model is None:
                result.append(_record(ids[i], params, 'dap_projected_qda_undefined', diagnostics=diagnostics))
                continue
        result.append(_record(ids[i], params, 'ok', model, diagnostics))
    return result


def fit_path(X, y, method, seed, config=None, selected_id=None):
    """Fit the declared candidates using training data only.

    The externally supplied seed is recorded by the benchmark. All algorithms
    here are deterministic for fixed X, y and configuration; no RNG is used.
    Lambda/threshold candidates are dimensionless ratios of fold-training-only
    maxima, so candidate identifiers stay comparable across CV folds/refitting.
    """
    X, y = _inputs(X, y)
    config = {} if config is None else dict(config)
    if method == 'DA-QDA':
        return _fit_da_path(X, y, config, selected_id)
    if method in ('SQDA', 'SQDA-LS'):
        return _fit_sqda_path(X, y, config, selected_id)
    if method == 'DAP':
        return _fit_dap_path(X, y, config, selected_id)
    raise ValueError(f'Unknown method {method}; choose from {METHODS}')
