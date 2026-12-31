"""Banded precision matrices with the three common radial distributions."""
from functools import lru_cache

import numpy as np
from scipy import integrate, linalg, optimize
from sklearn.model_selection import StratifiedKFold

from model1 import (
    MASTER_SEED, MEAN_DISTANCE, TARGET_ERROR, TEST_PER_CLASS, TRAIN_PER_CLASS, _sha,
)

P = 100
DIAGONALS = (2., 1.28, .64, .64, .32)
DISTRIBUTIONS = {"banded_normal": "normal", "banded_t3": "t3", "banded_mixture": "mixture"}
SCENARIOS = tuple(DISTRIBUTIONS)
# The seed component 60 identifies the AR(0.6) random stream.
STREAMS = {"normal": 0, "t3": 3, "mixture": 2}
KAPPAS = {
    "banded_normal": 2.299704332047171,
    "banded_t3": 2.0611977562082457,
    "banded_mixture": 2.142535591074009,
}

@lru_cache(None)
def _baseline():
    precision = DIAGONALS[0]*np.eye(P)
    for distance, value in enumerate(DIAGONALS[1:], 1):
        diagonal = np.diag(np.full(P-distance, value), distance)
        precision += diagonal+diagonal.T
    # B is upper triangular, Omega = B B'. For row innovations Z, solving
    # X B = Z is the forward Cholesky transform for covariance Omega^{-1}.
    lower = linalg.cholesky(precision[::-1, ::-1], lower=True)
    upper = lower[::-1, ::-1].copy()
    covariance = linalg.cho_solve((lower, True), np.eye(P))[::-1, ::-1].copy()
    direction = np.zeros(P)
    direction[[14, 24]] = [1., -1.]
    mean = MEAN_DISTANCE*direction/np.sqrt(direction @ precision @ direction)
    return precision, covariance, upper, mean


@lru_cache(None)
def population(kappa):
    omega1, sigma1, _, mean = _baseline()
    scales = np.ones(P)
    scales[:5], scales[5:10] = 1./np.sqrt(kappa), np.sqrt(kappa)
    scale_products = np.outer(scales, scales)
    return sigma1, sigma1*scale_products, omega1, omega1/scale_products, mean, scales


def class_bayes_errors(distribution, kappa):
    """Invert the class-specific characteristic functions of the oracle score."""
    _, _, omega1, omega2, mean, _ = population(kappa)
    values = linalg.eigvalsh(omega2, omega1)
    values = values[np.abs(values-1.) > 1e-12]
    h2 = float(mean @ omega1 @ mean)
    if not np.allclose(omega1 @ mean, omega2 @ mean, rtol=0., atol=1e-13):
        raise ArithmeticError("The mean and precision contrast are not separated")

    def class_error(weights):
        def integrand(t):
            z = h2*(1j*t-2*t*t)
            if distribution == "normal":
                radial = np.exp(z)
            elif distribution == "t3":
                radial = (1.-2.*z)**(-1.5)
            elif distribution == "mixture":
                radial = .8*np.exp(2.6*z)+.2*np.exp((2.6/9.)*z)
            else:
                raise ValueError(distribution)
            quadratic = np.exp(-.5*np.log1p(-2j*t*weights).sum())
            return (radial*quadratic).imag/t
        integral, error = integrate.quad(integrand, 0., np.inf, epsabs=2e-11,
                                         epsrel=2e-11, limit=250)
        if error > 1e-9:
            raise ArithmeticError("Oracle integration failed to reach the requested accuracy")
        return float(.5-integral/np.pi)

    return class_error(values-1.), class_error(1./values-1.)


def calibrate(scenario):
    distribution = DISTRIBUTIONS[scenario]
    return optimize.brentq(lambda k: np.mean(class_bayes_errors(distribution,k))-TARGET_ERROR,
                           1., 6., xtol=5e-13)


def scenario_fields(scenario):
    return dict(scenario=scenario, p=P, precision_model="Model 2",
                precision_diagonals=list(DIAGONALS), distribution=DISTRIBUTIONS[scenario],
                kappa=KAPPAS[scenario], mean_mahalanobis=MEAN_DISTANCE,
                bayes_target=TARGET_ERROR, bayes_error=TARGET_ERROR)


def seed_words(stream, scenario, rep):
    return [MASTER_SEED, stream, P, 60, STREAMS[DISTRIBUTIONS[scenario]], int(rep)]


def _data(scenario, rep, stream, per_class):
    distribution = DISTRIBUTIONS[scenario]
    _, _, _, _, mean, scales = population(KAPPAS[scenario])
    upper = _baseline()[2]
    rng = np.random.default_rng(np.random.SeedSequence(seed_words(stream,scenario,rep)))
    x = np.empty((2*per_class,P))
    for group in (0,1):
        z = rng.standard_normal((per_class,P))
        for j in range(P):
            for i in range(max(0,j-len(DIAGONALS)+1), j):
                z[:,j] -= upper[i,j]*z[:,i]
            z[:,j] /= upper[j,j]
        if group:
            z *= scales
        if distribution == "t3":
            z *= np.sqrt(1./rng.chisquare(3,size=per_class))[:,None]
        elif distribution == "mixture":
            z *= np.sqrt(np.where(rng.random(per_class)<.2,9.,1.)/2.6)[:,None]
        if group:
            z += mean
        x[group*per_class:(group+1)*per_class] = z
    return x, np.repeat(np.array([0,1],dtype=np.int8), per_class)


def training_case(scenario, rep):
    x, y = _data(scenario, rep, 101, TRAIN_PER_CLASS)
    cv_seed, solver_seed = (int(np.random.SeedSequence(seed_words(i,scenario,rep)).generate_state(1)[0])
                            for i in (303,404))
    folds = list(StratifiedKFold(5,shuffle=True,random_state=cv_seed).split(x,y))
    labels = np.empty(len(y),dtype=np.int8)
    for i, (_, hold) in enumerate(folds):
        labels[hold] = i
    meta = dict(scenario_fields(scenario), replication=int(rep), training_sha256=_sha(x,y),
                fold_sha256=_sha(labels), train_seed_words=seed_words(101,scenario,rep),
                solver_seed=solver_seed)
    return x, y, folds, meta


def test_case(scenario, rep):
    return _data(scenario, rep, 202, TEST_PER_CLASS)


@lru_cache(None)
def _oracle_coefficients(scenario):
    _, _, o1, o2, mu, _ = population(KAPPAS[scenario])
    diff = o2-o1
    quadratic = np.flatnonzero(np.any(diff != 0.,axis=1))
    beta = o2 @ mu
    linear = np.flatnonzero(beta != 0.)
    return quadratic, diff[np.ix_(quadratic,quadratic)], linear, beta[linear], float(mu @ beta)


def oracle_predict(x, scenario):
    quadratic, diff, linear, beta, constant = _oracle_coefficients(scenario)
    z = x[:,quadratic]
    score = ((z @ diff)*z).sum(axis=1)-2.*(x[:,linear] @ beta)+constant
    return (score < 0.).astype(np.int8)
