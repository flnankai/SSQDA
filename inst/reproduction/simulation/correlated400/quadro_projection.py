"""Original max-entry PSD ADMM iterates using a symmetric BLAS update and a fused prox."""
import ctypes
import os
from pathlib import Path
import sys

import numpy as np
from scipy import linalg
from scipy.linalg.blas import dsyrk

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / ("quadro_prox" + (".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"))
PTR = np.ctypeslib.ndpointer(dtype=np.float64, flags="ALIGNED")


def _native():
    dll = ctypes.CDLL(str(LIBRARY))
    dll.step.argtypes = [ctypes.c_int] + [PTR]*6 + [ctypes.c_double,PTR,ctypes.c_int,PTR]
    dll.step.restype = ctypes.c_int
    dll.rescale.argtypes = [ctypes.c_int,ctypes.c_double,PTR,PTR,PTR]
    dll.rescale.restype = None
    return dll


def symmetrize(lower):
    # Only the lower triangle is stored by DSYRK and read by LAPACK.
    return np.tril(lower) + np.tril(lower,-1).T


def project(A, tol=2e-7, max_iter=24000):
    native = _native()
    initial_min = float(linalg.eigvalsh(A,check_finite=False)[0])
    if initial_min>=0:
        return A.copy(),dict(iterations=0,initial_min_eigenvalue=initial_min,primal_objective=0.,
                             dual_lower_bound=0.,gap=0.,residual=0.)
    n = len(A)
    scale = max(1.,float(abs(A).max()))
    B = np.asfortranarray(A/scale)
    Y = B.copy(order="F")
    U = np.zeros_like(B)
    M = Y.copy(order="F")
    work = np.empty(n*(n+1)//2)
    t = np.zeros(1)
    report = np.zeros(4)
    rho = 2.
    for iteration in range(1, max(24000,max_iter)+1):
        w,v = linalg.eigh(M,lower=True,driver="evd",check_finite=False)
        neg = np.searchsorted(w,0.)
        P = M.copy(order="F")
        if neg:
            correction = v[:,:neg] * np.sqrt(-w[:neg])
            P = dsyrk(1., correction, beta=1., c=P, lower=True,overwrite_c=True)
        check = int(iteration%10 == 0)
        if not native.step(n,P,B,Y,U,M,work,1./rho,t,check,report):
            raise ArithmeticError("Failed to compute the l1 projection threshold")
        if not check:
            continue
        primal,residual,rp,rd = report
        # The source tests both conditions. The eigendecomposition used only
        # for its dual bound cannot change any update while residual > tol.
        if residual <= tol:
            eigz,vz = linalg.eigh(rho*U,lower=True,check_finite=False)
            kept = eigz>0
            Z = (vz[:,kept]*eigz[kept])@vz[:,kept].T
            Z /= max(1.,float(np.abs(Z).sum()))
            dual = max(0.,-float(np.sum(Z*B)))
            gap = max(0.,primal-dual)
            if gap<=tol:
                return scale*symmetrize(P), dict(iterations=iteration,
                    initial_min_eigenvalue=initial_min,primal_objective=scale*primal,
                    dual_lower_bound=scale*dual,gap=scale*gap,residual=scale*residual)
        rd *= rho
        if rp>10*rd and rho<1e5:
            rho *= 2
            native.rescale(n,.5,Y,U,M)
        elif rd>10*rp and rho>1e-5:
            rho *= .5
            native.rescale(n,2.,Y,U,M)
    raise RuntimeError("Max-norm PSD projection did not meet its primal-dual gap tolerance")
