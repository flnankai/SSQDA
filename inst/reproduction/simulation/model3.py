"""Random sparse precision matrices with a fixed realization per dimension."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import integrate, io, linalg, optimize
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from model1 import (
    MASTER_SEED, MEAN_DISTANCE, TARGET_ERROR, TEST_PER_CLASS, TRAIN_PER_CLASS, _sha,
)

DIMS = (100, 200, 400)
LAWS = ("normal", "t3", "mixture")
DISTRIBUTIONS = {f"model3_{p}_{law}": law for p in DIMS for law in LAWS}
SCENARIOS = tuple(DISTRIBUTIONS)
STREAMS = {"normal": 0, "t3": 3, "mixture": 2}
KAPPAS = {
    "model3_100_normal": 2.4561333890470705,
    "model3_100_t3": 2.1927567329642503,
    "model3_100_mixture": 2.283076560083632,
    "model3_200_normal": 2.3829434187258003,
    "model3_200_t3": 2.135434362529815,
    "model3_200_mixture": 2.2204489917310863,
    "model3_400_normal": 2.3802547582814753,
    "model3_400_t3": 2.133827984189266,
    "model3_400_mixture": 2.2185028194525813,
}
MATRIX_FILE = Path(__file__).with_name("precisions.mat")


@lru_cache(None)
def _baseline(p):
    if p not in DIMS:
        raise ValueError("Invalid dimension for Model 3.")
    field = "omega12" if p == 100 else f"omega{p}"
    omega = np.asarray(io.loadmat(MATRIX_FILE, variable_names=[field])[field], dtype=np.float64)
    if omega.shape != (p, p) or not np.array_equal(omega, omega.T):
        raise ValueError(f"Invalid precision matrix at p={p}")
    if p == 100:
        # The archived p=100 input was shifted first to 0.05. Apply
        # the final shift exactly as in the submitted experiment.
        minimum = float(linalg.eigvalsh(omega, subset_by_index=[0, 0])[0])
        omega[np.diag_indices(p)] += 0.10 - minimum
    # omega = U' U, hence factor factor' = omega^{-1} for factor = U^{-1}.
    upper = linalg.cholesky(omega, lower=False)
    factor = linalg.solve_triangular(upper, np.eye(p), lower=False)
    direction = np.zeros(p)
    direction[[14, 24]] = (1., -1.)
    mean = direction * (MEAN_DISTANCE / np.sqrt(direction @ omega @ direction))
    return omega, np.ascontiguousarray(factor), mean


def _scales(p, kappa):
    scales = np.ones(p)
    scales[:5] = 1. / np.sqrt(kappa)
    scales[5:10] = np.sqrt(kappa)
    return scales


def _spectral_terms(factor, omega, difference, other, mean):
    # The whitened difference has rank at most 20. It maps into the span
    # of the whitened first ten coordinate axes and first ten columns of omega.
    # Append the linear term so the projection also preserves its nullspace part.
    linear = factor.T @ (other @ mean)
    span = np.column_stack((factor[:10, :].T, factor.T @ omega[:, :10], linear))
    basis = linalg.qr(span, mode="economic")[0]
    reduced = factor @ basis
    quadratic = reduced.T @ difference @ reduced
    values, vectors = linalg.eigh((quadratic + quadratic.T) / 2.)
    linear_sq = (vectors.T @ (basis.T @ linear)) ** 2
    return values, linear_sq, float(mean @ other @ mean)


def _error_from_terms(terms, law):
    weights, linear_sq, constant = terms

    def integrand(t):
        denominators = 1. - 2j*t*weights
        phi_quadratic = np.exp(-0.5*np.log(denominators).sum())
        # Given covariance multiplier w the score after dividing by w has
        # characteristic function phi_quadratic * exp(z / w).
        z = 1j*t*constant - 2.*t*t*(linear_sq / denominators).sum()
        if law == "normal":
            phi_scale = np.exp(z)
        elif law == "t3":
            phi_scale = (1. - 2.*z) ** -1.5
        elif law == "mixture":
            phi_scale = .8*np.exp(2.6*z) + .2*np.exp((2.6/9.)*z)
        else:
            raise ValueError(law)
        return (phi_quadratic * phi_scale).imag / t

    integral, error = integrate.quad(integrand, 0., np.inf, epsabs=2.e-10,
                                     epsrel=2.e-10, limit=250)
    if error > 2.e-8:
        raise ArithmeticError(f"Bayes error integration failed for {law}: {error}")
    return .5 - integral / np.pi


def class_bayes_errors(p, law, kappa):
    omega1, factor1, mean = _baseline(p)
    scales = _scales(p, kappa)
    omega2 = omega1 / np.outer(scales, scales)
    factor2 = scales[:, None] * factor1
    difference = omega2 - omega1
    first = _spectral_terms(factor1, omega1, difference, omega2, mean)
    second = _spectral_terms(factor2, omega1, -difference, omega1, mean)
    return _error_from_terms(first, law), _error_from_terms(second, law)


@lru_cache(None)
def calibrations():
    result = {}
    with threadpool_limits(limits=1):
        for p in DIMS:
            for law in LAWS:
                def difference(kappa):
                    return np.mean(class_bayes_errors(p, law, kappa)) - TARGET_ERROR

                hi = 4.
                while difference(hi) > 0. and hi < 64.:
                    hi *= 2.
                kappa = optimize.brentq(difference, 1., hi, xtol=2.e-11)
                if abs(difference(kappa)) > 1.e-8:
                    raise ArithmeticError(f"Model 3 calibration failed at p={p} for {law}")
                result[f"model3_{p}_{law}"] = float(kappa)
    return result


class Population:
    def __init__(self, p, kappas=KAPPAS):
        if p not in DIMS:
            raise ValueError("Invalid dimension for Model 3.")
        self.P = p
        self.DISTRIBUTIONS = {f"model3_{p}_{law}": law for law in LAWS}
        self.SCENARIOS = tuple(self.DISTRIBUTIONS)
        self.KAPPAS = {s: float(kappas[s]) for s in self.SCENARIOS}
        self.repair_singular_beta = p >= 200
        self.matrix_max_iterations = 100
        self.select_among_fitted = True
        self.omega1, self.factor, self.mean = _baseline(p)

    def seed_words(self, stream, scenario, rep):
        law = self.DISTRIBUTIONS[scenario]
        return [MASTER_SEED, stream, self.P, 60, STREAMS[law], int(rep)]

    def scenario_fields(self, scenario):
        return dict(scenario=scenario, p=self.P, distribution=self.DISTRIBUTIONS[scenario],
                    precision_model="Model 3", kappa=self.KAPPAS[scenario],
                    mean_mahalanobis=MEAN_DISTANCE, bayes_target=TARGET_ERROR,
                    bayes_error=TARGET_ERROR, broad_probability=.2, variance_ratio=9.)

    def _data(self, scenario, rep, stream, n):
        rng = np.random.default_rng(np.random.SeedSequence(self.seed_words(stream, scenario, rep)))
        law = self.DISTRIBUTIONS[scenario]
        scales = _scales(self.P, self.KAPPAS[scenario])
        x = np.empty((2*n, self.P))
        for group in (0, 1):
            g = rng.standard_normal((n, self.P)) @ self.factor.T
            if group:
                g *= scales
            if law == "t3":
                g *= np.sqrt(1./rng.chisquare(3, n))[:, None]
            elif law == "mixture":
                g *= np.sqrt(np.where(rng.random(n) < .2, 9., 1.)/2.6)[:, None]
            if group:
                g += self.mean
            x[group*n:(group+1)*n] = g
        return x, np.repeat(np.array([0, 1], dtype=np.int8), n)

    def training_case(self, scenario, rep):
        x, y = self._data(scenario, rep, 101, TRAIN_PER_CLASS)
        cv_seed, solver_seed = (
            int(np.random.SeedSequence(self.seed_words(stream, scenario, rep)).generate_state(1)[0])
            for stream in (303, 404)
        )
        folds = list(StratifiedKFold(5, shuffle=True, random_state=cv_seed).split(x, y))
        labels = np.empty(len(y), dtype=np.int8)
        for j, (_, holdout) in enumerate(folds):
            labels[holdout] = j
        meta = dict(self.scenario_fields(scenario), replication=int(rep), training_sha256=_sha(x, y),
                    fold_sha256=_sha(labels), train_seed_words=self.seed_words(101, scenario, rep),
                    solver_seed=solver_seed)
        return x, y, folds, meta

    def test_case(self, scenario, rep):
        return self._data(scenario, rep, 202, TEST_PER_CLASS)

    @lru_cache(None)
    def _oracle(self, scenario):
        scales = _scales(self.P, self.KAPPAS[scenario])
        inv_change = 1./scales[:10] - 1.
        beta = ((self.omega1 @ (self.mean/scales))/scales)
        return inv_change, beta, self.mean @ beta

    def oracle_predict(self, x, scenario):
        # Expand (I+E) omega1 (I+E)-omega1; E is diagonal on ten coordinates.
        inv_change, beta, intercept = self._oracle(scenario)
        xe = x[:, :10] * inv_change
        cross = 2.*(x @ self.omega1[:, :10]) + xe @ self.omega1[:10, :10]
        score = np.einsum("ij,ij->i", xe, cross) - 2.*(x @ beta) + intercept
        return (score < 0.).astype(np.int8)
