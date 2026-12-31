"""Strict Farkas tests for the symmetric Dantzig problem with empirical Gram scatters."""
import hashlib

import numpy as np
from scipy import linalg


EPS = np.finfo(np.float64).eps


def _dyadic_integers(array):
    """Exactly lift binary64 numbers to integers with a common power-of-two denominator."""
    ratios = [float(v).as_integer_ratio() for v in array.flat]
    exponent = max(d.bit_length() for _, d in ratios) - 1
    values = [n << (exponent + 1 - d.bit_length()) for n, d in ratios]
    return np.asarray(values, dtype=object).reshape(array.shape), exponent


def _orthogonalize_last_row(rows):
    """Preserve the exact row span when the last centered row is nearly dependent."""
    scale = int(np.ceil(np.log2(np.max(np.abs(rows)))))
    f = np.ldexp(rows, -scale)
    weights = linalg.lstsq(f[:-1].T, f[-1], lapack_driver="gelsy", check_finite=False)[0]
    ints, _ = _dyadic_integers(f)
    coeff, shift = _dyadic_integers(weights)
    difference = ints[-1]*(1 << shift) - coeff@ints[:-1]
    width = max(abs(x).bit_length() for x in difference)
    if width == 0:
        return f[:-1].copy()
    # Rounding is confined to one row whose exact coordinates have magnitude < 1.
    f[-1] = [z/(1 << width) for z in difference]
    return f


class _ClassNull:
    def __init__(self, rows, *, affine=False):
        if affine:
            # Both the arithmetic mean and the geometric median belong to the
            # affine hull. Their centered observations annihilate this kernel.
            scale=int(np.ceil(np.log2(np.max(np.abs(rows)))))
            scaled=np.ldexp(rows,-scale)
            self.f=scaled[:-1]-scaled[-1]
        else:
            self.f = _orthogonalize_last_row(rows)
        m, p = self.f.shape
        u, s, vt = linalg.svd(self.f, full_matrices=True, check_finite=False)
        self.basis = vt[m:].T.copy()
        if s[-1] <= np.finfo(float).tiny:
            raise ArithmeticError("Rank of row-reduced training factors is unresolved")
        r = (vt[:m].T/s)@u.T
        self.f_error = 4*m*EPS
        self.f_norm = np.linalg.norm(self.f, 1)*(1+4*m*EPS)
        rn = np.linalg.norm(r, 1)*(1+4*p*EPS)
        defect = (np.linalg.norm(np.eye(m)-self.f@r, 1)*(1+4*m*EPS)
                  + 16*p*EPS*(1+self.f_norm*rn) + self.f_error*rn)
        if defect >= .5:
            raise ArithmeticError("No certified right inverse for the training factors")
        self.r_norm = rn/(1-defect)

    def correction(self, basis):
        """A nearby exact null basis differs by at most this induced one-norm."""
        m, p = self.f.shape
        un = np.linalg.norm(basis, 1)*(1+4*p*EPS)
        residual = (np.linalg.norm(self.f@basis, 1)*(1+4*m*EPS)
                    + (8*p*EPS*self.f_norm + self.f_error)*un)
        return self.r_norm*residual


def _class_rows(x, family, cov, cfg, group=None):
    import methods_ssqda as method
    n = len(x)
    if family == "sample":
        factors = x-x.mean(axis=0)
        reconstructed = (factors.T@factors)/(n-1)
    elif family == "huber":
        if group is None:
            group = method.class_moments(x, cfg)
        z = x-group["median"]
        lengths = np.linalg.norm(z,axis=1)
        factors = np.divide(z,lengths[:,None],out=np.zeros_like(z),where=lengths[:,None]>0)
        reconstructed = group["trace_huber"]*((factors.T@factors)/n)
    else:
        raise ValueError(family)
    error = (np.max(np.abs(reconstructed-cov))
             + 32*EPS*(n+4)*max(1.,np.max(np.diag(reconstructed))))
    if error > 1e-9 * max(1.,np.max(np.abs(cov))):
        raise ArithmeticError("Class factors do not reproduce the stated covariance")
    return factors, error


def beta_bounds(xf, yf, entry, family):
    """Compute certified lower bounds for the vector Dantzig feasibility radii."""
    from solver import linprog
    g0,g1=entry["groups"]
    rows=xf[yf==1]
    null=_ClassNull(rows,affine=True)
    u=null.basis
    p=len(u)
    if not u.shape[1]:
        return {}
    du=null.correction(u)
    un=np.linalg.norm(u,1)*(1+4*p*EPS)
    digest=hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
    cost=np.r_[np.zeros(p),-1.]
    bounds=[(-1.,1.)]*p+[(0.,None)]
    proofs={}
    for location in ("mean","median"):
        target=g1[location]-g0[location]
        maximum=float(np.max(np.abs(target)))
        if maximum==0:
            continue
        # If t U'delta = U'z with |z|<=1, 1/t is the minimum box radius.
        # The equality marginals propose a null vector; checking this vector
        # directly makes the lower bound independent of the LP termination status.
        result=linprog(cost,A_eq=np.column_stack((u.T,-u.T@target)),
                       b_eq=np.zeros(u.shape[1]),bounds=bounds,method="highs-ds",
                       options={"time_limit":3.})
        if not result.success:
            continue
        coeff=result.eqlin.marginals
        h=u@coeff
        mass=float(np.sum(np.abs(h)))
        if not mass:
            continue
        delta=(du+8*p*EPS*un)*np.sum(np.abs(coeff))*(1+4*p*EPS)
        data_error=8*p*EPS*max(1.,np.max(np.abs(xf)))
        target_error=data_error
        if location=="median":
            from huber_center_bound import median_error
            try:
                target_error+=sum(median_error(xf[yf==k],g) for k,g in enumerate((g0,g1)))
            except ArithmeticError:
                continue
        lower=((abs(target@h)-8*p*EPS*mass*maximum-delta*maximum)
               /(mass*(1+8*p*EPS)+delta) - 2*target_error)
        if lower>0:
            proofs[location]=dict(certified=True,lower_radius=float(lower),lambda_zero=maximum,
                                  kernel_correction_l1=float(delta),factor_sha256=digest,
                                  target_max_error=float(target_error),certificate="vector_empirical_affine_farkas")
    return proofs


def verify(xf, yf, a, b, lam, family):
    """Return a strict, roundoff-bounded infeasibility witness, or None."""
    import methods_ssqda as method
    from common import CONFIG
    cfg = method._settings(CONFIG.get("method_options",{}))
    factors = [_class_rows(xf[yf==k],family,cov,cfg) for k,cov in enumerate((a,b))]
    data=[xf[yf==k] for k in (0,1)]
    if family=="huber":
        from huber_center_bound import bound
        try:
            diagnostics=[bound(x,method.class_moments(x,cfg)) for x in data]
        except ArithmeticError:
            return None
        errors=[g["scatter_error"] for g in diagnostics]
    else:
        diagnostics=[]
        errors=[64*(len(x)+4)*EPS*max(1.,np.max(np.abs(x))**2) for x in data]
    target=a-b
    numerical_delta=4*EPS*np.max(np.abs(target))
    proof=_matrix_bound([_ClassNull(x,affine=True) for x in data],target,lam,
                        sum(errors)+numerical_delta,"symmetric_empirical_affine_farkas")
    if proof is None:
        return None
    # An independently checked lower bound for the literal, rounded Gram factors
    # distinguishes the extra near-null direction created by floating centering.
    binary=_matrix_bound([_ClassNull(rows) for rows,_ in factors],target,lam,
                         sum(err for _,err in factors)+numerical_delta,"symmetric_gram_null_farkas")
    proof.update(factor_sha256=[hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
                                for z,_ in factors], spatial_median_bounds=diagnostics,
                 rounded_gram_lower_radius=None if binary is None else binary["lower_radius"])
    return proof


def _matrix_bound(nulls,target,lam,target_error,kind):
    left, right = [basis.basis for basis in nulls]
    rot, singular, vt = linalg.svd(left.T@right, full_matrices=False, check_finite=False)
    if left.shape[1]!=right.shape[1] or np.max(singular)>=1-1e-8:
        return None
    u, v = left@rot, right@vt.T
    d = np.outer(singular,singular)
    un, vn = (np.linalg.norm(t,1)*(1+4*len(target)*EPS) for t in (u,v))
    du, dv = (ns.correction(t) for ns,t in zip(nulls,(u,v)))
    maximum = np.max(np.abs(target))
    radius = lam
    prior = np.clip(target,-radius,radius)
    trial = prior
    for it in range(1,2401):
        t = target-trial
        cu, cv = u.T@t@u, v.T@t@v
        cu = (cu-d*cv)/(1-d*d)
        cv = cv-d*cu
        cu, cv = (cu+cu.T)/2, (cv+cv.T)/2
        h = (u@cu)@u.T+(v@cv)@v.T
        current = np.clip(trial+h,-radius,radius)
        trial = current+((it-1)/(it+2))*(current-prior)
        prior = current
        if it%8:
            continue
        mass = np.sum(np.abs(h))
        inner = np.sum(target*h)
        if mass==0 or inner <= lam*mass:
            continue
        # Correct U and V into the exact nullspaces of the empirical Gram factors.
        # Entrywise l1 bounds for U*C*U' use induced column norms for both bases.
        sum_guard = 1+8*h.size*EPS
        mu, mv = (sum_guard*np.sum(np.abs(c)) for c in (cu,cv))
        work = un*un*mu+vn*vn*mv
        delta = ((2*un+du)*du*mu + (2*vn+dv)*dv*mv + 32*len(target)*EPS*work)
        mass_upper = mass*sum_guard+delta
        lower = (inner-8*h.size*EPS*mass*maximum-delta*maximum)/mass_upper - target_error
        if lower > lam+max(1e-8*maximum,target_error):
            return dict(certified=True, lower_radius=float(lower), lower_ratio=float(lower/lam),
                        lambda_value=float(lam), kernel_correction_l1=float(delta),
                        witness_l1_upper=float(mass_upper), target_max_error=float(target_error),
                        iterations=it,certificate=kind)
    return None
