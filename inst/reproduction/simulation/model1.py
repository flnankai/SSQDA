"""Shared AR(1) correlation, unequal means and variances, and calibrated Bayes risk."""
from functools import lru_cache
import hashlib
import math

import numpy as np
from scipy import integrate, linalg, optimize
from sklearn.model_selection import StratifiedKFold


P = 100
TRAIN_PER_CLASS = 200
TEST_PER_CLASS = 5000
MASTER_SEED = 2026110917
TARGET_ERROR = 0.12
MEAN_DISTANCE = 0.8
DISTRIBUTIONS = ("normal", "t3", "mixture")
DESIGNS = {f"ar60_{d}": (0.6, d) for d in DISTRIBUTIONS}
STREAMS = {"normal": 0, "t3": 3, "mixture": 2}
SCENARIOS = tuple(DESIGNS)
KAPPAS = {
    "ar60_normal": 2.69869282586064,
    "ar60_t3": 2.379792718527539,
    "ar60_mixture": 2.48854132171122,
}


def population(rho, kappa):
    idx = np.arange(P)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    sd = np.ones(P)
    sd[:5], sd[5:10] = 1. / np.sqrt(kappa), np.sqrt(kappa)
    omega = np.diag(np.r_[1., np.full(P-2, 1.+rho*rho), 1.])
    omega += np.diag(np.full(P-1, -rho), 1) + np.diag(np.full(P-1, -rho), -1)
    omega /= 1.-rho*rho
    mu = np.zeros(P)
    mu[[14, 24]] = np.array([1.,-1.]) * MEAN_DISTANCE * np.sqrt((1.-rho*rho)/(2.*(1.+rho*rho)))
    return corr, corr*np.outer(sd,sd), omega, omega/np.outer(sd,sd), mu, sd


def class_bayes_errors(rho, dist, kappa):
    """Invert the conditional quadratic-score characteristic functions at zero."""
    _, _, o1, o2, mu, _ = population(rho,kappa)
    eig = linalg.eigvalsh(o2, o1)
    eig = eig[np.abs(eig-1.) > 1.e-12]
    h2 = float(mu @ o1 @ mu)
    if not np.allclose(o1 @ mu, o2 @ mu, rtol=0.,atol=1.e-13):
        raise ValueError("Mean signal is not separated from the quadratic signal")

    def tail(weights):
        def integrand(t):
            z = h2 * (1j*t - 2*t*t)
            if dist=="normal":
                radial = np.exp(z)
            elif dist=="t3":
                radial = (1.-2.*z)**(-1.5)
            elif dist=="mixture":
                radial = .8*np.exp(2.6*z) + .2*np.exp((2.6/9.)*z)
            else:
                raise ValueError(dist)
            phi = radial * np.exp(-.5*np.log1p(-2j*t*weights).sum())
            return phi.imag / t
        val, err = integrate.quad(integrand,0.,np.inf,epsabs=2.e-11,epsrel=2.e-11,limit=250)
        if err > 1.e-9:
            raise ArithmeticError("Oracle integration tolerance not achieved")
        return .5 - val / math.pi
    return tail(eig-1.), tail(1./eig-1.)


def calibrate(scenario):
    rho,dist = DESIGNS[scenario]
    objective = lambda k: np.mean(class_bayes_errors(rho,dist,k)) - TARGET_ERROR
    return optimize.brentq(objective, 1., 6., xtol=5.e-13)


@lru_cache(None)
def scenario_fields(scenario):
    rho,dist = DESIGNS[scenario]
    kappa = KAPPAS[scenario]
    return dict(scenario=scenario,p=P,rho=rho,kappa=kappa,distribution=dist,
                mean_mahalanobis=MEAN_DISTANCE,bayes_target=TARGET_ERROR,bayes_error=TARGET_ERROR)


def _words(stream,scenario,rep):
    rho,dist = DESIGNS[scenario]
    return [MASTER_SEED,stream,P,round(100*rho),STREAMS[dist],int(rep)]


def _sha(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).view(np.uint8))
    return h.hexdigest()


@lru_cache(None)
def _parameters(scenario):
    return population(DESIGNS[scenario][0],KAPPAS[scenario])


def _data(scenario,rep,stream,n):
    rho,dist = DESIGNS[scenario]
    _,_,_,_,mu,sd = _parameters(scenario)
    rng = np.random.default_rng(np.random.SeedSequence(_words(stream,scenario,rep)))
    result = np.empty((2*n,P))
    for k in (0,1):
        g = rng.standard_normal((n,P))
        g[:,1:] *= np.sqrt(1.-rho*rho)
        for j in range(1,P):
            g[:,j] += rho*g[:,j-1]
        if k:
            g *= sd
        if dist=="t3":
            g *= np.sqrt(1./rng.chisquare(3,size=n))[:,None]
        elif dist=="mixture":
            g *= np.sqrt(np.where(rng.random(n)<.2,9.,1.)/2.6)[:,None]
        if k:
            g += mu
        result[k*n:(k+1)*n] = g
    return result,np.repeat(np.array([0,1],dtype=np.int8),n)


def training_case(scenario,rep):
    x,y = _data(scenario,rep,101,TRAIN_PER_CLASS)
    cv_seed,solver_seed = (int(np.random.SeedSequence(_words(i,scenario,rep)).generate_state(1)[0])
                           for i in (303,404))
    folds = list(StratifiedKFold(5,shuffle=True,random_state=cv_seed).split(x,y))
    labels = np.empty(len(y),dtype=np.int8)
    for i,(_,hold) in enumerate(folds):
        labels[hold] = i
    meta = dict(scenario_fields(scenario),replication=int(rep),training_sha256=_sha(x,y),
                fold_sha256=_sha(labels),train_seed_words=_words(101,scenario,rep),solver_seed=solver_seed)
    return x,y,folds,meta


def test_case(scenario,rep):
    return _data(scenario,rep,202,TEST_PER_CLASS)


def oracle_predict(x,scenario):
    """Equal determinants and a common decreasing density generator give the distance rule."""
    _,_,o1,o2,mu,_ = _parameters(scenario)
    d = o2[:11,:11]-o1[:11,:11]
    beta = o2 @ mu
    active = np.flatnonzero(beta)
    qdiff = ((x[:,:11] @ d)*x[:,:11]).sum(axis=1) - 2.*(x[:,active] @ beta[active]) + mu @ beta
    return (qdiff<0.).astype(np.int8)
