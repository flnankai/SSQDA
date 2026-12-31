"""Certify a difficult symmetric Dantzig fit by projection onto the full operator graph.

The coordinates of a symmetric matrix are packed with sqrt(2) on off-diagonals,
so Euclidean distance equals Frobenius distance. For K(X)=(S1 X S2 + S2 X S1)/2,
the variable pair (x,z) lies on z=Kx-b. The other proximal step applies the original
weighted L1 objective to x and the original residual box to z. A face suggested by
Douglas--Rachford iteration is useful only after the full primal/dual check.
"""
from time import perf_counter

import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve

import fast_dantzig
from newton_dantzig import reduced_face
from solver import symmetric_dtrace_seed


def solve(s1, s2, lam, *, tol=1.e-6, warm=None, dual_warm=None, seconds=450.):
    started = perf_counter()
    master = fast_dantzig._Master(s1, s2)
    i, j = master.i, master.j
    weights = np.sqrt(master.weight)
    dimension = len(i)
    if lam >= master.lzero or dimension > 5050:
        return None

    def pack(x):
        return x[i,j]*weights

    def unpack(x):
        matrix = np.empty_like(s1)
        matrix[i,j] = matrix[j,i] = x/weights
        return matrix

    def apply(x):
        return pack(fast_dantzig._operator(unpack(x), s1, s2))

    # The graph projection uses (I+K'K)^(-1), with K symmetric in these
    # coordinates. Form the Gram matrix once, then reuse its Cholesky factor.
    operator = np.empty((dimension, dimension), order="F")
    all_ids = np.arange(dimension)
    for start in range(0, dimension, 128):
        rows = all_ids[start:start+128]
        operator[rows,:] = master.block(rows,all_ids)*weights[rows,None]/weights
    gram = blas.dsyrk(1., operator, lower=True)
    del operator
    gram.flat[::dimension+1] += 1.
    factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    del gram

    step = .12
    seed, _ = symmetric_dtrace_seed(s1,s2,lam,initial=warm,max_iter=500,kkt_tolerance=1.e-7)
    x = pack(seed)
    target = pack(s1-s2)
    z = apply(x)-target
    # Start on the graph. The D-trace seed supplies a primal starting value,
    # with a fresh dual for this penalty.
    width = lam*weights
    offset = apply(target)
    stages = {150,350,700,1300,2200,3500,5000,8000,12000,20000}
    for iteration in range(1,20001):
        x_prox = np.sign(x)*np.maximum(np.abs(x)-step*weights,0.)
        z_prox = np.clip(z,-width,width)
        rhs = 2.*x_prox-x + apply(2.*z_prox-z) + offset
        x_graph = cho_solve(factor,rhs,overwrite_b=True,check_finite=False)
        z_graph = apply(x_graph)-target
        x += 1.7*(x_graph-x_prox)
        z += 1.7*(z_graph-z_prox)
        if iteration not in stages:
            continue
        primal = unpack(x_prox)
        dual = unpack(np.sign(z)*np.maximum(np.abs(z)-width,0.)/step)
        for fraction in (.95,.85):
            polished = reduced_face(s1,s2,lam,primal,dual,fraction=fraction)
            if polished is not None:
                result = fast_dantzig.envelope_result(s1,s2,lam,*polished,tol,started,
                    "full_graph_Douglas_Rachford_active_face",iteration)
                if result is not None:
                    return result
        if perf_counter()-started >= seconds:
            break
    return None
