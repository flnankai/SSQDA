"""Independent solvers for the manuscript's constrained D and beta programs.

The matrix solver uses the exact entrywise-l1 objective and the original
max-norm constraint.  Symmetry is imposed without loss of an optimum.
No ridge, D-trace loss, or support restriction is added.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from types import SimpleNamespace
import numpy as np
import warnings
from scipy.optimize import linprog as _scipy_linprog, OptimizeWarning
from scipy import sparse


def linprog(*args,**kwargs):
    """Single-thread HiGHS, including SciPy's documented option passthrough."""
    kwargs['options']=dict(kwargs.get('options',{}),threads=1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected:.*threads',
                                category=OptimizeWarning)
        return _scipy_linprog(*args,**kwargs)


def _linprog_basis(objective, aa, bb, bounds, method, remaining,
                   col_names, row_names, previous):
    """The same LP through SciPy's bundled HiGHS, preserving simplex bases.

    This uses the installed SciPy 1.17 private binding solely as an optional
    acceleration. The public linprog path remains available as a fallback.
    Named variables/rows permit exact remapping when columns/rows are added.
    """
    from scipy.optimize._highspy import _core as hc
    # In phase II the final slack is fixed at zero.  Use one ranged row,
    # b-lambda <= M(a+ - a-) <= b+lambda, rather than duplicating +/-M.
    ranged = bool(bounds[-1][1]==0.)
    if ranged:
        nr=len(bb)//2
        matrix=sparse.csc_matrix(aa[:nr,:-1])
        row_lower=-np.asarray(bb[nr:],dtype=float)
        row_upper=np.asarray(bb[:nr],dtype=float)
        objective=np.asarray(objective[:-1],dtype=float)
        bounds=bounds[:-1]
        col_names=col_names[:-1]
        row_names=[('range',name[1]) for name in row_names[:nr]]
    else:
        matrix=sparse.csc_matrix(aa)
        row_lower=np.full(len(bb),-np.inf)
        row_upper=np.asarray(bb,dtype=float)
    if previous is not None and previous.get('ranged')!=ranged:
        previous=None
    h=hc._Highs()
    h.setOptionValue('output_flag',False)
    # Match the public linprog calls in this worker.
    h.setOptionValue('threads',1)
    h.setOptionValue('parallel','off')
    h.setOptionValue('time_limit',float(remaining))
    h.setOptionValue('primal_feasibility_tolerance',1e-9)
    h.setOptionValue('dual_feasibility_tolerance',1e-9)
    h.setOptionValue('solver','simplex' if previous is not None else ('ipm' if method=='highs-ipm' else 'simplex'))
    lp=hc.HighsLp()
    lp.num_col_=matrix.shape[1];lp.num_row_=matrix.shape[0]
    lp.col_cost_=np.asarray(objective,dtype=float)
    lp.col_lower_=np.asarray([(-np.inf if a is None else a) for a,b in bounds],dtype=float)
    lp.col_upper_=np.asarray([(np.inf if b is None else b) for a,b in bounds],dtype=float)
    lp.row_lower_=row_lower
    lp.row_upper_=row_upper
    lp.a_matrix_.format_=hc.MatrixFormat.kColwise
    lp.a_matrix_.num_col_=lp.num_col_;lp.a_matrix_.num_row_=lp.num_row_
    lp.a_matrix_.start_=matrix.indptr.astype(np.int32)
    lp.a_matrix_.index_=matrix.indices.astype(np.int32)
    lp.a_matrix_.value_=matrix.data
    h.passModel(lp)
    if previous is not None:
        basis=hc.HighsBasis()
        basis.col_status=[previous['columns'].get(name,hc.HighsBasisStatus.kLower) for name in col_names]
        basis.row_status=[previous['rows'].get(name,hc.HighsBasisStatus.kBasic) for name in row_names]
        basis.valid=True
        h.setBasis(basis)
    h.run()
    status=h.getModelStatus();sol=h.getSolution();info=h.getInfo()
    oldbasis=h.getBasis()
    state=None
    if oldbasis.valid:
        state={'columns':dict(zip(col_names,oldbasis.col_status)),
               'rows':dict(zip(row_names,oldbasis.row_status)),'ranged':ranged}
    mapping={hc.HighsModelStatus.kOptimal:0,hc.HighsModelStatus.kTimeLimit:1,
             hc.HighsModelStatus.kIterationLimit:1,hc.HighsModelStatus.kInfeasible:2,
             hc.HighsModelStatus.kUnbounded:3}
    numeric=mapping.get(status,4)
    solution=np.asarray(sol.col_value,dtype=float)
    marginal=np.asarray(sol.row_dual,dtype=float)
    if ranged:
        solution=np.r_[solution,0.]
        marginal=np.r_[np.minimum(marginal,0.),-np.maximum(marginal,0.)]
    result=SimpleNamespace(success=(numeric==0),status=numeric,
        message='HiGHS '+str(status),
        nit=int(info.simplex_iteration_count+info.ipm_iteration_count),
        x=solution,ineqlin=SimpleNamespace(marginals=marginal))
    return result,state


@dataclass
class SolveResult:
    x: np.ndarray
    status: str
    iterations: int
    objective: float
    residual_max: float
    violation: float
    lambda_zero: float
    seconds: float
    dual_lower: float = np.nan
    relative_gap: float = np.nan
    metadata: dict[str, Any] = field(default_factory=dict)


def _sym(a):
    a = np.asarray(a, dtype=float)
    return (a + a.T) * 0.5


def soft(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)


def d_operator(a, s1, s2):
    """L(A), restricted to symmetric A; adjoint is the same operator."""
    t = s1 @ a @ s2
    return (t + t.T) * 0.5


def zero_threshold(s1, s2):
    return float(np.max(np.abs(np.asarray(s1) - np.asarray(s2))))


def solve_d_lp(s1, s2, lam, *, time_limit=120.0):
    """Exact symmetric LP for validation; intended for small p.

    Upper-triangular coordinates have objective weights 1 on the diagonal
    and 2 off the diagonal, matching the full entrywise absolute sum.
    """
    start = perf_counter()
    s1, s2 = _sym(s1), _sym(s2)
    p = len(s1)
    b = s1 - s2
    lzero = float(np.max(np.abs(b)))
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    if lam >= lzero:
        return SolveResult(np.zeros_like(s1), "zero_optimum", 0, 0., lzero,
                           0., lzero, perf_counter()-start, 0., 0.)
    i, j = np.triu_indices(p)
    k, l = i.copy(), j.copy()
    mat = 0.5 * (
        s1[i[:, None], k[None, :]] * s2[l[None, :], j[:, None]]
        + s2[i[:, None], k[None, :]] * s1[l[None, :], j[:, None]]
    )
    off = (k != l)
    mat += 0.5 * (
        s1[i[:, None], l[None, :]] * s2[k[None, :], j[:, None]]
        + s2[i[:, None], l[None, :]] * s1[k[None, :], j[:, None]]
    ) * off[None, :]
    d = len(i)
    weights = np.where(i == j, 1.0, 2.0)
    aa = np.block([[mat, -mat], [-mat, mat]])
    bb = np.r_[b[i, j] + lam, -b[i, j] + lam]
    res = linprog(
        np.r_[weights, weights], A_ub=aa, b_ub=bb, bounds=(0, None),
        method="highs", options={"time_limit": time_limit,
            "dual_feasibility_tolerance": 1e-9,
            "primal_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        return SolveResult(np.full_like(s1, np.nan), f"lp_status_{res.status}",
                           int(res.nit or 0), np.nan, np.nan, np.nan, lzero,
                           perf_counter()-start, metadata={"message": res.message})
    v = res.x[:d] - res.x[d:]
    out = np.zeros_like(s1)
    out[i, j] = v
    out[j, i] = v
    residual = float(np.max(np.abs(d_operator(out, s1, s2) - b)))
    return SolveResult(out, "optimal_lp", int(res.nit or 0),
                       float(np.sum(np.abs(out))), residual,
                       max(0., residual-lam), lzero, perf_counter()-start,
                       float(res.fun), 0., {"lp_objective": float(res.fun)})


def _spd_anchor(s1, s2, b, condition_limit=1e12):
    """An exactly feasible population-equation anchor for nonsingular inputs."""
    e1 = np.linalg.eigvalsh(s1)
    e2 = np.linalg.eigvalsh(s2)
    if min(e1[0], e2[0]) <= 0:
        return None, None
    if max(e1[-1]/e1[0], e2[-1]/e2[0]) > condition_limit:
        return None, None
    p = len(s1)
    anchor = _sym(np.linalg.solve(s2, np.eye(p))
                  - np.linalg.solve(s1, np.eye(p)))
    r0 = float(np.max(np.abs(d_operator(anchor, s1, s2) - b)))
    return anchor, r0


def solve_d_pdhg(s1, s2, lam, *, max_iter=30000, tol=1e-5,
                 gap_tol=None, check_every=25, precondition=True,
                 balance=None, start=None, dual_start=None,
                 repair=True, return_history=False):
    """Matrix-free primal-dual solve of the exact Dantzig program.

    min_A ||A||_1 subject to ||L(A)-B||_max <= lam.

    With symmetric inputs L is self-adjoint.  PDHG updates are
      Y <- soft(Y + sigma*(L(Abar)-B), sigma*lam)
      A <- soft(A - tau*L(Y), tau).
    Diagonal step sizes use rigorous absolute-row-sum bounds on the
    Kronecker operator.  Their weighted operator norm is at most 0.95.

    For SPD inputs a feasible anchor inv(S2)-inv(S1) permits a conservative
    primal feasibility repair.  Convergence then requires a primal-dual
    certificate for the repaired output, not just a small iterate change.
    Singular inputs are reported as approximate unless the iterates meet
    explicit feasibility and gap tolerances. No ridge is silently added.
    """
    tic = perf_counter()
    s1, s2 = _sym(s1), _sym(s2)
    if s1.shape != s2.shape or s1.ndim != 2 or s1.shape[0] != s1.shape[1]:
        raise ValueError("s1 and s2 must be conformable square matrices")
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    p = len(s1)
    b = s1 - s2
    lzero = float(np.max(np.abs(b)))
    if lam >= lzero:
        return SolveResult(np.zeros_like(s1), "zero_optimum", 0, 0., lzero,
                           0., lzero, perf_counter()-tic, 0., 0.,
                           {"dual": np.zeros_like(s1), "zero_exact": True})
    anchor, anchor_r = _spd_anchor(s1, s2, b) if repair else (None, None)
    if lam == 0 and anchor is not None:
        return SolveResult(anchor, "unique_zero_lambda_spd", 0,
                           float(np.sum(np.abs(anchor))), anchor_r, anchor_r,
                           lzero, perf_counter()-tic,
                           metadata={"anchor_residual": anchor_r})
    if gap_tol is None:
        gap_tol = tol
    if balance is None:
        balance = max(lzero, 1e-3)
    if balance <= 0:
        raise ValueError("balance must be positive")
    if precondition:
        r1, r2 = np.sum(np.abs(s1), axis=1), np.sum(np.abs(s2), axis=1)
        rowbound = 0.5 * (np.outer(r1, r2) + np.outer(r2, r1))
        scale = max(float(np.max(rowbound)), 1.0)
        zero_rows = rowbound <= 1e-15 * scale
        if np.any(zero_rows & (np.abs(b) > lam)):
            return SolveResult(np.full_like(s1, np.nan),
                               "infeasible_zero_operator_row", 0, np.nan,
                               np.nan, np.nan, lzero, perf_counter()-tic)
        denom = np.maximum(rowbound, 1e-12*scale)
    else:
        denom = max(float(np.linalg.norm(s1, 2)*np.linalg.norm(s2, 2)), 1e-12)
    tau, sigma = 0.95*balance/denom, 0.95/(balance*denom)
    a = np.zeros_like(s1) if start is None else _sym(start).copy()
    y = np.zeros_like(s1) if dual_start is None else _sym(dual_start).copy()
    abar = a.copy()
    history = []
    abs_tol = tol * max(1., lzero)
    status = "iteration_limit"
    chosen = a
    lower, relgap, residual, violation = 0., np.inf, lzero, lzero-lam
    obj = float(np.sum(np.abs(a)))
    repair_fraction = 0.
    last_raw = a.copy()
    for it in range(1, max_iter+1):
        y = soft(y + sigma*(d_operator(abar, s1, s2)-b), sigma*lam)
        ly = d_operator(y, s1, s2)
        anew = soft(a - tau*ly, tau)
        abar = 2*anew-a
        a = anew
        if it % check_every and it != max_iter:
            continue
        rr = float(np.max(np.abs(d_operator(a, s1, s2)-b)))
        raw_obj = float(np.sum(np.abs(a)))
        dual_scale = max(1., float(np.max(np.abs(ly))))
        yfeas = y/dual_scale
        lower = max(0., float(-np.sum(b*yfeas)-lam*np.sum(np.abs(yfeas))))
        chosen = a
        repair_fraction = 0.
        if anchor is not None and rr > lam and lam > anchor_r:
            alpha = float(np.clip((lam-anchor_r)/(rr-anchor_r), 0., 1.))
            chosen = alpha*a + (1-alpha)*anchor
            repair_fraction = 1-alpha
        obj = float(np.sum(np.abs(chosen)))
        residual = float(np.max(np.abs(d_operator(chosen, s1, s2)-b)))
        violation = max(0., residual-lam)
        relgap = abs(obj-lower)/max(1., obj, lower)
        if return_history:
            history.append((it, raw_obj, obj, lower, rr, residual, relgap))
        if violation <= abs_tol and relgap <= gap_tol and rr-lam <= abs_tol:
            status = "certified_spd" if anchor is not None else "converged_tolerance"
            break
    last_raw = a.copy()
    meta = {
        "dual": y.copy(), "raw_solution": last_raw,
        "raw_residual": float(np.max(np.abs(d_operator(last_raw, s1, s2)-b))),
        "raw_objective": float(np.sum(np.abs(last_raw))),
        "anchor_residual": anchor_r, "repair_fraction": repair_fraction,
        "diagonal_preconditioner": bool(precondition),
        "balance": float(balance), "primal_tolerance": float(abs_tol),
        "gap_tolerance": float(gap_tol),
    }
    if return_history:
        meta["history"] = history
    return SolveResult(_sym(chosen), status, it, obj, residual, violation,
                       lzero, perf_counter()-tic, lower, relgap, meta)


def solve_beta_lp(sigma, mean_difference, lam, *, time_limit=120.0):
    """Exact sparse beta LP, including the exact zero-feasibility shortcut."""
    tic = perf_counter()
    sigma = _sym(sigma)
    delta = np.asarray(mean_difference, dtype=float)
    p = len(delta)
    lzero = float(np.max(np.abs(delta)))
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    if lam >= lzero:
        return SolveResult(np.zeros(p), "zero_optimum", 0, 0., lzero,
                           0., lzero, perf_counter()-tic, 0., 0.)
    aa = np.block([[sigma, -sigma], [-sigma, sigma]])
    bb = np.r_[delta+lam, -delta+lam]
    res = linprog(np.ones(2*p), A_ub=aa, b_ub=bb, bounds=(0, None),
                  method="highs", options={"time_limit": time_limit,
                    "dual_feasibility_tolerance": 1e-9,
                    "primal_feasibility_tolerance": 1e-9})
    if not res.success:
        return SolveResult(np.full(p, np.nan), f"lp_status_{res.status}",
                           int(res.nit or 0), np.nan, np.nan, np.nan, lzero,
                           perf_counter()-tic, metadata={"message": res.message})
    beta = res.x[:p]-res.x[p:]
    rr = float(np.max(np.abs(sigma@beta-delta)))
    eta = res.ineqlin.marginals[:p]-res.ineqlin.marginals[p:]
    dual_scale = max(1.,float(np.max(np.abs(sigma.T@eta))))
    lower = max(0.,float((delta@eta-lam*np.sum(np.abs(eta)))/dual_scale))
    value = float(np.sum(np.abs(beta)))
    gap = max(0.,value-lower)/max(1.,value)
    status = ('optimal_lp' if gap<=1e-6 and rr-lam<=1e-8*max(1.,lzero)
              else 'beta_certificate_failure')
    return SolveResult(beta, status, int(res.nit or 0),
                       value, rr, max(0., rr-lam), lzero,
                       perf_counter()-tic, lower, gap,
                       {"dual_max":float(np.max(np.abs(sigma.T@(eta/dual_scale))))})


def _symmetric_columns(s1, s2, rows_i, rows_j, active):
    k, l = rows_i[active], rows_j[active]
    mat = 0.5 * (
        s1[rows_i[:, None], k[None, :]] * s2[l[None, :], rows_j[:, None]]
        + s2[rows_i[:, None], k[None, :]] * s1[l[None, :], rows_j[:, None]]
    )
    mat += 0.5 * (
        s1[rows_i[:, None], l[None, :]] * s2[k[None, :], rows_j[:, None]]
        + s2[rows_i[:, None], l[None, :]] * s1[k[None, :], rows_j[:, None]]
    ) * (k != l)[None, :]
    return sparse.csc_matrix(mat)


def solve_d_column_generation(s1, s2, lam, *, tol=1e-6,
                              batch_size=64, max_columns=2500,
                              max_rounds=60, time_limit=180.0,
                              initial_support=None, seed_iterations=0,
                              generate_rows=True, lp_method="highs-ipm",
                              verbose=False, max_rows=None,
                              max_matrix_entries=12000000,reuse_basis=False,
                              initial_dual=None,initial_basis_primal=None):
    """Certified symmetric LP by row/column generation, for sparse p=100.

    Missing rows are added from FULL primal residuals; missing coefficient
    columns are added using the exact full-matrix dual violation max|L(U)|.
    The final primal and dual are checked for the unrestricted matrix program.
    Setting generate_rows=False includes all output rows from the outset.
    Thus this is not support screening used as an unverified replacement of
    the original optimization problem.

    A phase-I minimax LP obtains feasibility before the l1 objective is solved.
    Only statuses certified_column_generation/zero_optimum are certificates.
    max_columns is a resource cap, never a claim that the support is known.
    """
    tic = perf_counter()
    s1, s2 = _sym(s1), _sym(s2)
    p = len(s1)
    b = s1-s2
    lzero = float(np.max(np.abs(b)))
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    if lam >= lzero:
        return SolveResult(np.zeros_like(s1), "zero_optimum", 0, 0., lzero,
                           0., lzero, perf_counter()-tic, 0., 0.)
    ii, jj = np.triu_indices(p)
    d = len(ii)
    upper_b = b[ii, jj]
    mask = ii == jj
    rowmask = ((ii == jj) | (np.abs(upper_b) > lam)) if generate_rows else np.ones(d, bool)
    initial_feasible = False
    if initial_support is not None:
        initial_support = np.asarray(initial_support)
        if initial_support.shape == (p, p):
            mask |= np.abs(initial_support[ii, jj]) > 1e-9
            candidate = _sym(initial_support)
            candidate[np.abs(candidate)<=1e-9] = 0.
            initial_feasible = bool(np.max(np.abs(d_operator(candidate,s1,s2)-b))
                                    <=lam+1e-10*max(1.,lzero))
        else:
            mask[np.asarray(initial_support, dtype=int)] = True
    if seed_iterations > 0:
        seed = solve_d_pdhg(s1, s2, lam, max_iter=seed_iterations,
                           check_every=seed_iterations, precondition=False,
                           repair=False, tol=1e-3, gap_tol=1e-3)
        raw = seed.metadata.get("raw_solution", seed.x)
        mask |= np.abs(raw[ii, jj]) > 1e-8
    if initial_basis_primal is not None:
        mask |= np.abs(np.asarray(initial_basis_primal)[ii,jj])>1e-9
    if initial_dual is not None:
        rowmask |= np.abs(np.asarray(initial_dual)[ii,jj])>1e-9
    if np.sum(mask) > max_columns:
        return SolveResult(np.full_like(s1, np.nan), "column_limit_at_start",
                           0, np.nan, np.nan, np.nan, lzero, perf_counter()-tic,
                           metadata={"active_columns": int(np.sum(mask))})
    active = np.flatnonzero(mask)
    # Build only the current restricted matrix.  Storing every output row
    # for every active column would exceed a gigabyte at p=400.
    last_x = np.zeros_like(s1)
    last_obj = np.nan
    last_lower = 0.
    last_dual = np.zeros_like(s1)
    last_gap = np.inf
    last_residual = lzero
    phase_one = not initial_feasible
    total_nit = 0
    records = []
    lp_failures = []
    basis_binding_failures = []
    basis_state = None
    if reuse_basis and initial_dual is not None and initial_basis_primal is not None:
        try:
            from scipy.optimize._highspy import _core as hc
            primal_seed=np.asarray(initial_basis_primal)[ii,jj]
            dual_seed=np.asarray(initial_dual)[ii,jj]
            support=np.flatnonzero(np.abs(primal_seed)>1e-7)
            available=np.flatnonzero(rowmask)
            if len(support)<=len(available):
                # A suggested LP basis, never a statistical support restriction.
                # HiGHS repairs a nonoptimal/numerically imperfect basis, and the
                # final unrestricted primal and dual certificate remains required.
                faces=available[np.argsort(np.abs(dual_seed[available]))[-len(support):]] if len(support) else np.array([],int)
                columns={}
                for index in support:
                    columns[('positive' if primal_seed[index]>0 else 'negative',int(index))]=hc.HighsBasisStatus.kBasic
                rows={('range',int(index)):(hc.HighsBasisStatus.kUpper if dual_seed[index]>0 else hc.HighsBasisStatus.kLower) for index in faces}
                basis_state=dict(columns=columns,rows=rows,ranged=True)
        except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
            basis_binding_failures.append(dict(stage='initial_basis',
                exception=type(exc).__name__,message=str(exc)))
            reuse_basis=False
            basis_state=None
    for round_index in range(1, max_rounds+1):
        remain = time_limit-(perf_counter()-tic)
        if remain <= 0:
            status = "time_limit"
            break
        m = len(active)
        rowidx = np.flatnonzero(rowmask)
        nr = len(rowidx)
        if max_rows is not None and nr > max_rows:
            status = "row_resource_limit"
            break
        if nr*m > max_matrix_entries:
            status = "matrix_memory_resource_limit"
            break
        ri, rj = ii[rowidx], jj[rowidx]
        ci, cj = ii[active], jj[active]
        dense = 0.5*(s1[ri[:,None],ci[None,:]]*s2[cj[None,:],rj[:,None]]
                    +s2[ri[:,None],ci[None,:]]*s1[cj[None,:],rj[:,None]])
        dense += 0.5*(s1[ri[:,None],cj[None,:]]*s2[ci[None,:],rj[:,None]]
                     +s2[ri[:,None],cj[None,:]]*s1[ci[None,:],rj[:,None]])*(ci!=cj)[None,:]
        rowmat = sparse.csc_matrix(dense)
        del dense
        rowb = upper_b[rowidx]
        weights = np.where(ii[active] == jj[active], 1., 2.)
        # Both phases have identical named variables. The final variable is
        # the phase-I slack, fixed exactly to zero in the original l1 phase.
        ones = -sparse.csc_matrix(np.ones((nr,1)))
        aa = sparse.bmat([[rowmat,-rowmat,ones],[-rowmat,rowmat,ones]],format='csc')
        bb = np.r_[rowb+lam,-rowb+lam]
        objective = (np.r_[np.zeros(2*m),1.] if phase_one else np.r_[weights,weights,0.])
        bounds = [(0.,None)]*(2*m)+[(0.,None if phase_one else 0.)]
        lp = None
        if reuse_basis:
            cn=[('positive',int(a)) for a in active]+[('negative',int(a)) for a in active]+[('phase_slack',0)]
            rn=[('upper',int(a)) for a in rowidx]+[('lower',int(a)) for a in rowidx]
            try:
                lp,basis_state = _linprog_basis(objective,aa,bb,bounds,lp_method,remain,cn,rn,basis_state)
            except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
                # Only optional-binding exceptions switch engines. A returned
                # numerical LP failure remains subject to the original failure
                # and Phase-I policy below, never silently labelled successful.
                basis_binding_failures.append(dict(stage='restricted_lp',
                    round=round_index,exception=type(exc).__name__,message=str(exc)))
                reuse_basis=False
                basis_state=None
        if lp is None:
            lp = linprog(objective, A_ub=aa, b_ub=bb, bounds=bounds,
                         method=lp_method, options={"time_limit": remain,
                             "primal_feasibility_tolerance": 1e-9,
                             "dual_feasibility_tolerance": 1e-9})
        total_nit += int(lp.nit or 0)
        if not lp.success:
            lp_failures.append({"round":round_index,"phase":1 if phase_one else 2,
                "status":int(lp.status),"message":str(lp.message)})
            if not phase_one and (lp.status == 2 or
                (lp.status == 4 and ("primal_status is Infeasible" in str(lp.message)
                 or "kUnknown" in str(lp.message)))):
                # Added output rows may require additional coefficient
                # columns.  A phase-I dual supplies valid pricing then.
                phase_one = True
                continue
            status = f"restricted_lp_status_{lp.status}"
            break
        coef = lp.x[:m]-lp.x[m:2*m]
        last_x = np.zeros_like(s1)
        last_x[ii[active], jj[active]] = coef
        last_x[jj[active], ii[active]] = coef
        last_obj = float(np.sum(np.abs(last_x)))
        full_residual_matrix = d_operator(last_x, s1, s2)-b
        last_residual = float(np.max(np.abs(full_residual_matrix)))
        eta = np.zeros(d)
        eta[rowidx] = lp.ineqlin.marginals[:nr]-lp.ineqlin.marginals[nr:2*nr]
        # Upper-triangle dual coordinates use half weight off-diagonal
        # when embedded into the full Frobenius inner product.
        uu = np.zeros_like(s1)
        vv = eta/np.where(ii == jj, 1., 2.)
        uu[ii, jj] = vv
        uu[jj, ii] = vv
        lu = d_operator(uu, s1, s2)
        score = np.abs(lu[ii, jj])
        if phase_one:
            phase_t = float(lp.x[-1])
            records.append({"round": round_index, "phase": 1, "columns": m,
                            "rows": nr,
                            "phase_t": phase_t, "seconds": perf_counter()-tic})
            if verbose:
                print(records[-1], flush=True)
            if phase_t <= 1e-8*max(1., lzero):
                # Minimize l1 before choosing new output rows: an arbitrary
                # phase-I feasible point can have unnecessarily large l1
                # norm and spuriously trigger thousands of inactive rows.
                phase_one = False
                continue
            threshold = 1e-10
        else:
            dual_scale = max(1., float(np.max(score)))
            last_dual = -uu/dual_scale
            last_lower = max(0., float((np.dot(upper_b, eta)
                             -lam*np.sum(np.abs(eta)))/dual_scale))
            last_gap = max(0., last_obj-last_lower)/max(1., last_obj)
            records.append({"round": round_index, "phase": 2, "columns": m,
                            "rows": nr,
                            "objective": last_obj, "lower": last_lower,
                            "gap": last_gap, "dual_max": float(np.max(score)),
                            "seconds": perf_counter()-tic})
            if verbose:
                print(records[-1], flush=True)
            bad_rows = np.flatnonzero((~rowmask) &
                (np.abs(full_residual_matrix[ii, jj]) > lam+1e-8*max(1., lzero)))
            if len(bad_rows):
                chosen_rows = bad_rows[np.argsort(
                    np.abs(full_residual_matrix[ii[bad_rows], jj[bad_rows]])
                )[-4*batch_size:]]
                rowmask[chosen_rows] = True
                continue
            if last_gap <= tol and last_residual-lam <= 1e-8*max(1., lzero):
                status = "certified_column_generation"
                break
            threshold = 1.+1e-8
        candidates = np.flatnonzero((~mask) & (score > threshold))
        if len(candidates) == 0:
            status = "infeasible_phase_one_certificate" if phase_one else "dual_precision_limit"
            break
        room = max_columns-len(active)
        if room <= 0:
            status = "column_limit"
            break
        batch = min(batch_size, room, len(candidates))
        chosen = candidates[np.argsort(score[candidates])[-batch:]]
        mask[chosen] = True
        active = np.r_[active, chosen]
    else:
        status = "round_limit"
    return SolveResult(last_x, status, total_nit, last_obj, last_residual,
                       max(0., last_residual-lam), lzero, perf_counter()-tic,
                       last_lower, last_gap,
                       {"active_columns": active, "rounds": round_index,
                        "active_rows": np.flatnonzero(rowmask),
                        "phase_one_remaining": phase_one, "records": records,
                        "lp_failures":lp_failures,
                        "basis_binding_failures":basis_binding_failures,
                        "reuse_simplex_basis":bool(reuse_basis),
                        "initial_support_had_feasible_point":initial_feasible,
                        "dual":last_dual})


def normalized_lambda_grid(s1, s2, ratios=None):
    if ratios is None:
        ratios = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.00, 1.20)
    return zero_threshold(s1, s2)*np.asarray(ratios, dtype=float)


# Generic active-face proposals; every acceptance checks the full original LP.
from collections import deque
from scipy import linalg

def _operator(A, S0, S1):
    value = S0@A@S1
    return .5*(value+value.T)


def _block(S0, S1, ii, jj, rows, cols):
    ri, rj, ci, cj = ii[rows], jj[rows], ii[cols], jj[cols]
    K = .5*(S0[ri[:,None],ci]*S1[cj,rj[:,None]]
            +S1[ri[:,None],ci]*S0[cj,rj[:,None]])
    K += .5*(S0[ri[:,None],cj]*S1[ci,rj[:,None]]
             +S1[ri[:,None],cj]*S0[ci,rj[:,None]])*(ci != cj)[None,:]
    return K


def _evaluate_face(S0, S1, lam, B, ii, jj, S, T, signs):
    K = _block(S0, S1, ii, jj, T, S)
    rhs = B[ii[T],jj[T]]+lam*signs
    weightsS = np.where(ii[S] == jj[S], 1., 2.)
    with warnings.catch_warnings():
        warnings.simplefilter('error', linalg.LinAlgWarning)
        factors = linalg.lu_factor(K, check_finite=False)
        coefficients = linalg.lu_solve(factors, rhs, check_finite=False)
        eta = linalg.lu_solve(factors, -weightsS*np.sign(coefficients), trans=1,
                              check_finite=False)
    if not (np.all(np.isfinite(coefficients)) and np.all(np.isfinite(eta))):
        raise linalg.LinAlgError('Nonfinite face solution')
    A, Y = np.zeros_like(B), np.zeros_like(B)
    A[ii[S],jj[S]] = coefficients
    A[jj[S],ii[S]] = coefficients
    embedded = eta/np.where(ii[T] == jj[T], 1., 2.)
    Y[ii[T],jj[T]] = embedded
    Y[jj[T],ii[T]] = embedded
    residual = _operator(A,S0,S1)-B
    dual_image = _operator(Y,S0,S1)
    scale = max(1., float(np.max(np.abs(dual_image))))
    lower = float((-np.sum(B*Y)-lam*np.abs(Y).sum())/scale)
    objective = float(np.abs(A).sum())
    residual_max = float(np.max(np.abs(residual)))
    relative_gap = (objective-lower)/max(1., objective, abs(lower))
    diagnostic = dict(objective=objective, dual_lower=lower,
                      residual_max=residual_max, violation=max(0.,residual_max-lam),
                      relative_gap=relative_gap, unscaled_dual_norm=scale,
                      active_columns=len(S), active_rows=len(T),
                      wrong_dual_signs=int(np.count_nonzero(eta*signs < -1e-10)))
    return A, Y/scale, residual, dual_image, coefficients, eta, diagnostic


def polish_dantzig_face(S0, S1, lam, raw, dual, *, max_trials=16,
                        primal_tol=1e-8, gap_tol=1e-6, support_tol=1e-9,
                        max_basis=3000, time_limit=10.):
    """Try generic numerical faces; accept only a full primal-dual certificate.

    Returns a dictionary. On success status='certified_active_face', x and
    dual are full p by p matrices, and objective/residual/gap are certificates
    for the ORIGINAL unrestricted problem. On failure x=dual=None and status
    names the failure; diagnostic attempts remain available. This function
    never treats an approximate or restricted solution as an optimum.
    """
    start = perf_counter()
    S0, S1, raw, dual = [np.asarray(a,dtype=float) for a in (S0,S1,raw,dual)]
    if any(a.shape != S0.shape for a in (S1,raw,dual)) or S0.ndim != 2 or S0.shape[0] != S0.shape[1]:
        raise ValueError('All matrix inputs must be conformable square arrays')
    if not all(np.all(np.isfinite(a)) for a in (S0,S1,raw,dual)) or lam < 0:
        raise ValueError('Finite matrix inputs and nonnegative lambda are required')
    S0, S1, raw, dual = [.5*(a+a.T) for a in (S0,S1,raw,dual)]
    B = S0-S1
    p = len(B)
    ii,jj = np.triu_indices(p)
    dimension = len(ii)
    every = np.arange(dimension)
    primal_upper = raw[ii,jj]
    dual_upper = dual[ii,jj]
    S = np.flatnonzero(np.abs(primal_upper) > support_tol)
    T = np.flatnonzero(np.abs(dual_upper) > support_tol)
    primal_residual = (_operator(raw,S0,S1)-B)[ii,jj]
    dual_price = np.abs(_operator(dual,S0,S1)[ii,jj])
    queue = deque()
    seen = set()
    records = []
    absolute_tol = primal_tol*max(1.,float(np.max(np.abs(B))))

    def add_face(cols, rows, signs, origin, front=False):
        cols,rows,signs = np.asarray(cols,dtype=int),np.asarray(rows,dtype=int),np.asarray(signs,dtype=float)
        if not len(cols) or len(cols) != len(rows) or len(cols) > max_basis:
            return
        if len(np.unique(cols)) != len(cols) or len(np.unique(rows)) != len(rows):
            return
        # Canonical ordering makes repeated proposals detectable.
        ci,ri = np.argsort(cols),np.argsort(rows)
        cols,rows,signs = cols[ci],rows[ri],signs[ri]
        signs = np.where(signs >= 0,1.,-1.)
        key = (cols.tobytes(),rows.tobytes(),signs.tobytes())
        if key in seen:
            return
        seen.add(key)
        item = (cols,rows,signs,origin)
        queue.appendleft(item) if front else queue.append(item)

    signsT = np.sign(dual_upper[T])
    if len(T) >= len(S) and len(T):
        missing = len(T)-len(S)
        available = np.setdiff1d(every,S)
        priced = available[np.argsort(-dual_price[available],kind='stable')]
        add_face(np.r_[S,priced[:missing]],T,signsT,'initial_dual_priced_columns')
        # If just one column is uncertain, retain alternate priced columns.
        if missing == 1:
            for col in priced[1:1+max_trials//2]:
                add_face(np.r_[S,col],T,signsT,'alternate_dual_priced_column')
        if len(S):
            strong_rows = np.argsort(-np.abs(dual_upper[T]),kind='stable')[:len(S)]
            add_face(S,T[strong_rows],signsT[strong_rows],'initial_drop_weak_dual_rows')
    elif len(S):
        strongest = np.argsort(-np.abs(primal_upper[S]),kind='stable')[:len(T)]
        add_face(S[strongest],T,signsT,'initial_drop_weak_primal_columns')
        available = np.setdiff1d(every,T)
        near_boundary = available[np.argsort(-np.abs(primal_residual[available]),kind='stable')]
        extra = near_boundary[:len(S)-len(T)]
        add_face(S,np.r_[T,extra],np.r_[signsT,np.sign(primal_residual[extra])],
                 'initial_primal_residual_rows')
    if len(S) == len(T):
        add_face(S,T,signsT,'initial_equal_face')

    for trial in range(1,max_trials+1):
        if not queue or perf_counter()-start >= time_limit:
            break
        cols,rows,signs,origin = queue.popleft()
        tic = perf_counter()
        try:
            A,Y,residual,dual_image,coefficients,eta,dg = _evaluate_face(
                S0,S1,lam,B,ii,jj,cols,rows,signs)
        except (linalg.LinAlgError,linalg.LinAlgWarning) as exc:
            records.append(dict(trial=trial,origin=origin,status='singular_face',
                                seconds=perf_counter()-tic,message=str(exc)))
            continue
        record = dict(trial=trial,origin=origin,seconds=perf_counter()-tic,**dg)
        records.append(record)
        if dg['violation'] <= absolute_tol and -1e-9 <= dg['relative_gap'] <= gap_tol:
            return dict(status='certified_active_face',x=A,dual=Y,seconds=perf_counter()-start,
                        iterations=trial,**dg,
                        metadata=dict(records=records,primal_support=cols,dual_support=rows,
                                      full_unrestricted_certificate=True,
                                      primal_tolerance=absolute_tol,gap_tolerance=gap_tol))
        # Failed guessed faces propose repairs from FULL violations, not truth.
        inactive_cols = np.setdiff1d(every,cols)
        inactive_rows = np.setdiff1d(every,rows)
        prices = np.abs(dual_image[ii,jj])
        residual_values = residual[ii,jj]
        if len(inactive_cols) and len(inactive_rows):
            entering_col = inactive_cols[np.argmax(prices[inactive_cols])]
            entering_row = inactive_rows[np.argmax(np.abs(residual_values[inactive_rows]))]
            if (prices[entering_col] > 1.+1e-8 or
                abs(residual_values[entering_row]) > lam+absolute_tol):
                add_face(np.r_[cols,entering_col],np.r_[rows,entering_row],
                         np.r_[signs,np.sign(residual_values[entering_row])],
                         'full_violation_add_row_and_column',front=True)
            # Single replacements are useful when a near-zero active coefficient
            # or an incorrectly signed active multiplier came from an early iterate.
            if prices[entering_col] > 1.+1e-8:
                weak = int(np.argmin(np.abs(coefficients)))
                replaced = cols.copy();replaced[weak] = entering_col
                add_face(replaced,rows,signs,'dual_violation_replace_weak_column')
            wrong = np.flatnonzero(eta*signs < -1e-10)
            if len(wrong) and abs(residual_values[entering_row]) >= lam-absolute_tol:
                weak = wrong[np.argmax(np.abs(eta[wrong]))]
                replaced = rows.copy();replaced[weak] = entering_row
                new_signs = signs.copy();new_signs[weak] = np.sign(residual_values[entering_row])
                add_face(cols,replaced,new_signs,'primal_violation_replace_wrong_dual_row')
    reason = 'face_time_limit' if perf_counter()-start >= time_limit else 'no_certified_active_face'
    return dict(status=reason,x=None,dual=None,seconds=perf_counter()-start,
                iterations=len(records),metadata=dict(records=records,
                    initial_primal_support=len(S),initial_dual_support=len(T),
                    full_unrestricted_certificate=False))


def symmetric_dtrace_seed(s1,s2,penalty,*,initial=None,max_iter=1000,
                          kkt_tolerance=1e-7,target_constraint=None):
    """Auxiliary FISTA support proposal, never an accepted Dantzig solution."""
    started=perf_counter()
    b=s1-s2
    lipschitz=max(float(np.linalg.eigvalsh(s1)[-1]*np.linalg.eigvalsh(s2)[-1]),1e-12)
    a=np.zeros_like(b) if initial is None else _sym(initial).copy()
    extrapolated=a.copy(); momentum=1.
    kkt=np.inf;residual=np.inf
    for iteration in range(1,max_iter+1):
        new=soft(extrapolated-(d_operator(extrapolated,s1,s2)-b)/lipschitz,
                 penalty/lipschitz)
        if np.sum((extrapolated-new)*(new-a))>0:
            next_momentum=1.;extrapolated=new.copy()
        else:
            next_momentum=.5*(1+np.sqrt(1+4*momentum*momentum))
            extrapolated=new+(momentum-1)/next_momentum*(new-a)
        a,momentum=new,next_momentum
        if iteration%50==0 or iteration==max_iter:
            gradient=d_operator(a,s1,s2)-b
            active=a!=0
            kk=np.maximum(np.abs(gradient)-penalty,0.)
            kk[active]=np.abs(gradient[active]+penalty*np.sign(a[active]))
            kkt=float(np.max(kk));residual=float(np.max(np.abs(gradient)))
            if kkt<=kkt_tolerance and (target_constraint is None or residual<target_constraint):
                break
    return a,dict(iterations=iteration,seconds=perf_counter()-started,
                  auxiliary_penalty=float(penalty),kkt_max=kkt,residual_max=residual,
                  used_only_as_numerical_seed=True)


def solve_d_certified(s1,s2,lam,*,tol=1e-6,initial=None,dual_initial=None,
                      pdhg_iterations=(5000,20000,50000,100000),balance=.1,
                      face_max_trials=16,face_max_basis=3000,
                      lp_time_limit=30.,lp_retry_time_limit=30.,
                      max_columns=5050,max_rounds=120,batch_size=96,
                      max_matrix_entries=12000000):
    """Certified Dantzig solve: numerical iterates, exact face check, then LP.

    PDHG and an auxiliary D-trace solution only propose numerical faces.
    Acceptance always checks the unrestricted original primal/dual problem.
    No true support, coefficient, mean or covariance enters this algorithm.
    """
    started=perf_counter()
    from dantzig_face_simplex import simplex_polish_dantzig_face as fast_simplex
    s1,s2=_sym(s1),_sym(s2)
    lzero=zero_threshold(s1,s2)
    if lam>=lzero:
        return solve_d_column_generation(s1,s2,lam)
    seed,seed_diagnostic=symmetric_dtrace_seed(s1,s2,(1-1e-5)*lam,
        initial=initial,kkt_tolerance=1e-7,target_constraint=lam)
    # A short dual warm-up is deterministic and uses only the fitting matrices.
    warm=solve_d_pdhg(s1,s2,lam,max_iter=5000,check_every=5000,
        start=seed,dual_start=dual_initial,precondition=False,repair=False,
        balance=3.*balance,tol=1e-8,gap_tol=tol)
    # The short dual warm-up is followed by the feasible FISTA primal point.
    # This is a numerical initial condition, not the accepted estimator.
    raw=seed.copy();dual=warm.metadata['dual']
    stages=[]
    completed=0
    final=warm
    for target in pdhg_iterations:
        target=int(target)
        chunk=max(0,target-completed)
        if chunk:
            final=solve_d_pdhg(s1,s2,lam,max_iter=chunk,check_every=chunk,
                start=raw,dual_start=dual,precondition=False,repair=False,
                balance=balance,tol=1e-8,gap_tol=tol)
            raw,dual=final.metadata['raw_solution'],final.metadata['dual']
        completed=target
        if final.status in ('certified_spd','converged_tolerance'):
            final.status='certified_primal_dual'
            final.seconds=perf_counter()-started
            yy=final.metadata['dual']
            final.metadata['dual']=yy/max(1.,float(np.max(np.abs(d_operator(yy,s1,s2)))))
            final.metadata.update(seed=seed_diagnostic,pdhg_stages=stages,
                                  full_unrestricted_certificate=True)
            return final
        fast=fast_simplex(s1,s2,lam,raw,dual,max_pivots=300,
            primal_tol=1e-8,gap_tol=tol,max_basis=face_max_basis,
            time_limit=6.,refactor_every=25)
        initial_polish_status=fast['status']
        polished=fast
        if fast['status']!='certified_active_face_simplex':
            polished=polish_dantzig_face(s1,s2,lam,raw,dual,max_trials=face_max_trials,
                primal_tol=1e-8,gap_tol=tol,max_basis=face_max_basis,time_limit=5.)
            if polished['status']!='certified_active_face':
                pivoted=simplex_polish_dantzig_face(s1,s2,lam,raw,dual,
                    max_pivots=120,primal_tol=1e-8,gap_tol=tol,
                    max_basis=face_max_basis,time_limit=6.)
                if pivoted['status']=='certified_active_face_simplex':
                    polished=pivoted
        stages.append(dict(total_pdhg_iterations=5000+target,
            raw_residual=float(final.metadata['raw_residual']),raw_objective=float(final.metadata['raw_objective']),
            pdhg_gap=float(final.relative_gap),initial_polish_status=initial_polish_status,
            polish_status=polished['status'],
            fast_simplex_seconds=float(fast['seconds']),fast_simplex_pivots=int(fast['iterations']),
            polish_seconds=float(polished['seconds']),polish_trials=int(polished['iterations'])))
        if polished['status'] in ('certified_active_face','certified_active_face_simplex'):
            return SolveResult(polished['x'],polished['status'],5000+target,
                polished['objective'],polished['residual_max'],polished['violation'],
                lzero,perf_counter()-started,polished['dual_lower'],polished['relative_gap'],
                dict(dual=polished['dual'],raw_solution=polished['x'],
                     seed=seed_diagnostic,pdhg_stages=stages,
                     face_metadata=polished['metadata'],full_unrestricted_certificate=True))
    # Retain a genuinely feasible seed point for the same original program.
    # Its columns are united with the PDHG proposal for the LP basis repair.
    if seed_diagnostic['residual_max']>=lam:
        seed,seed_diagnostic=symmetric_dtrace_seed(s1,s2,.98*lam,
            initial=seed,kkt_tolerance=1e-7,target_constraint=lam,max_iter=2000)
    args=dict(tol=tol,max_columns=max_columns,max_rounds=max_rounds,
        batch_size=batch_size,max_matrix_entries=max_matrix_entries,
        initial_support=seed,initial_basis_primal=raw,initial_dual=dual,
        reuse_basis=True)
    result=solve_d_column_generation(s1,s2,lam,time_limit=lp_time_limit,
                                    lp_method='highs-ipm',**args)
    attempts=[dict(status=result.status,seconds=result.seconds,
                   relative_gap=result.relative_gap,violation=result.violation)]
    if result.status not in ('certified_column_generation','zero_optimum') and lp_retry_time_limit>0:
        if np.all(np.isfinite(result.x)) and np.any(result.x):
            args['initial_support']=result.x
        args['reuse_basis']=False
        retry=solve_d_column_generation(s1,s2,lam,time_limit=lp_retry_time_limit,
                                       lp_method='highs-ds',**args)
        attempts.append(dict(status=retry.status,seconds=retry.seconds,
            relative_gap=retry.relative_gap,violation=retry.violation))
        result=retry
    result.seconds=perf_counter()-started
    result.metadata.update(seed=seed_diagnostic,pdhg_stages=stages,
                           fallback_lp_attempts=attempts)
    return result


# Feasible-face primal simplex with full unrestricted checks after each pivot.
def _factor(S0,S1,B,lam,ii,jj,S,T,senses):
    K = _block(S0,S1,ii,jj,T,S)
    with warnings.catch_warnings():
        warnings.simplefilter('error',linalg.LinAlgWarning)
        lu = linalg.lu_factor(K,check_finite=False)
        x = linalg.lu_solve(lu,B[ii[T],jj[T]]+lam*senses,check_finite=False)
        weights = np.where(ii[S]==jj[S],1.,2.)
        eta = linalg.lu_solve(lu,-weights*np.sign(x),trans=1,check_finite=False)
    A,Y = np.zeros_like(B),np.zeros_like(B)
    A[ii[S],jj[S]]=x;A[jj[S],ii[S]]=x
    v=eta/np.where(ii[T]==jj[T],1.,2.)
    Y[ii[T],jj[T]]=v;Y[jj[T],ii[T]]=v
    r=_operator(A,S0,S1)-B
    g=_operator(Y,S0,S1)
    scale=max(1.,float(np.max(np.abs(g))))
    obj=float(np.abs(A).sum())
    lower=float((-np.sum(B*Y)-lam*np.abs(Y).sum())/scale)
    dg=dict(objective=obj,dual_lower=lower,relative_gap=(obj-lower)/max(1.,obj,abs(lower)),
            residual_max=float(np.max(np.abs(r))),violation=max(0.,float(np.max(np.abs(r)))-lam),
            unscaled_dual_norm=scale,wrong_dual_signs=int(np.sum(eta*senses < -1e-9)),
            active_columns=len(S),active_rows=len(T))
    return lu,x,eta,A,Y/scale,r,g,dg


def simplex_polish_dantzig_face(S0,S1,lam,raw,dual,*,max_pivots=100,
                                primal_tol=1e-8,gap_tol=1e-6,support_tol=1e-9,
                                max_basis=3000,time_limit=10.):
    """Return a certified original LP solution, or explicit failure diagnostics."""
    start=perf_counter()
    S0,S1,raw,dual=[.5*(np.asarray(v,dtype=float)+np.asarray(v,dtype=float).T)
                   for v in (S0,S1,raw,dual)]
    B=S0-S1;p=len(B);ii,jj=np.triu_indices(p);allidx=np.arange(len(ii))
    S=np.flatnonzero(np.abs(raw[ii,jj])>support_tol)
    T=np.flatnonzero(np.abs(dual[ii,jj])>support_tol)
    senses=np.sign(dual[ii[T],jj[T]])
    pricing=np.abs(_operator(dual,S0,S1)[ii,jj])
    if len(T)>len(S):
        inactive=np.setdiff1d(allidx,S)
        add=inactive[np.argsort(-pricing[inactive],kind='stable')[:len(T)-len(S)]]
        S=np.r_[S,add]
    elif len(S)>len(T):
        take=np.argsort(-np.abs(raw[ii[S],jj[S]]),kind='stable')[:len(T)]
        S=S[take]
    records=[];status='pivot_limit';last=None
    absolute_tol=primal_tol*max(1.,float(np.max(np.abs(B))))
    if not len(S) or len(S)!=len(T) or len(S)>max_basis:
        return dict(status='unsupported_initial_face',x=None,dual=None,seconds=perf_counter()-start,
                    iterations=0,metadata=dict(records=records))
    visited=set()
    for iteration in range(max_pivots+1):
        if perf_counter()-start>time_limit:
            status='face_simplex_time_limit';break
        key=(tuple(sorted(S.tolist())),tuple(sorted(zip(T.tolist(),senses.tolist()))))
        if key in visited:
            status='face_simplex_cycle';break
        visited.add(key)
        try:
            lu,x,eta,A,Y,r,g,dg=_factor(S0,S1,B,lam,ii,jj,S,T,senses)
        except (linalg.LinAlgError,linalg.LinAlgWarning) as exc:
            status='singular_face';records.append(dict(iteration=iteration,message=str(exc)));break
        last=(A,Y,dg)
        record=dict(iteration=iteration,seconds=perf_counter()-start,**dg)
        records.append(record)
        if dg['violation']>absolute_tol:
            status='initial_or_pivot_face_not_primal_feasible';break
        if -1e-9<=dg['relative_gap']<=gap_tol:
            return dict(status='certified_active_face_simplex',x=A,dual=Y,
                        seconds=perf_counter()-start,iterations=iteration,**dg,
                        metadata=dict(records=records,primal_support=S,dual_support=T,
                                      full_unrestricted_certificate=True))
        if iteration==max_pivots:break

        wrong=np.flatnonzero(eta*senses < -1e-9)
        direction=np.zeros_like(B)
        entering_col=None;leaving_row=None
        if len(wrong):
            # Release the binding row whose multiplier points the wrong way.
            leaving_row=int(wrong[np.argmax(np.abs(eta[wrong]))])
            rhs=np.zeros(len(T));rhs[leaving_row]=-senses[leaving_row]
            dx=linalg.lu_solve(lu,rhs,check_finite=False)
            direction[ii[S],jj[S]]=dx;direction[jj[S],ii[S]]=dx
            candidates_rows=np.setdiff1d(allidx,np.delete(T,leaving_row))
            pivot_kind='release_wrong_dual_row'
        else:
            inactive=np.setdiff1d(allidx,S)
            if not len(inactive):status='no_entering_column';break
            gradient=g[ii,jj]
            entering_col=int(inactive[np.argmax(np.abs(gradient[inactive]))])
            if abs(gradient[entering_col]) <= 1.+1e-9:
                status='face_dual_precision_limit';break
            sign=-np.sign(gradient[entering_col])
            column=_block(S0,S1,ii,jj,T,np.array([entering_col]))[:,0]
            dx=linalg.lu_solve(lu,-sign*column,check_finite=False)
            direction[ii[S],jj[S]]=dx;direction[jj[S],ii[S]]=dx
            direction[ii[entering_col],jj[entering_col]]=sign
            direction[jj[entering_col],ii[entering_col]]=sign
            candidates_rows=np.setdiff1d(allidx,T)
            pivot_kind='enter_dual_violating_column'
        dr=_operator(direction,S0,S1)[ii,jj]
        residual=r[ii,jj]
        # First coefficient to hit zero, keeping all current coefficient signs.
        coefficient_candidates=np.flatnonzero(x*dx < -1e-16)
        best_time=np.inf;event=None;index=None;new_sense=None
        if len(coefficient_candidates):
            times=-x[coefficient_candidates]/dx[coefficient_candidates]
            j=int(np.argmin(times));best_time=float(times[j])
            event='coefficient_zero';index=int(coefficient_candidates[j])
        # First currently free output constraint to hit either box boundary.
        moving=candidates_rows[np.abs(dr[candidates_rows])>1e-12]
        if len(moving):
            bound=lam*np.sign(dr[moving])
            times=(bound-residual[moving])/dr[moving]
            # At an already binding row a zero-length degenerate pivot is valid.
            valid=times >= -1e-8
            if np.any(valid):
                valid_rows=moving[valid];times=np.maximum(times[valid],0.)
                j=int(np.argmin(times))
                if times[j] < best_time:
                    best_time=float(times[j]);event='constraint_bound';index=int(valid_rows[j])
                    new_sense=float(np.sign(dr[index]))
        record.update(pivot_kind=pivot_kind,step=best_time,event=event)
        if event is None or not np.isfinite(best_time):
            status='no_finite_ratio_event';break
        if event=='coefficient_zero':
            if entering_col is not None:
                S=S.copy();S[index]=entering_col
            else:
                S=np.delete(S,index);T=np.delete(T,leaving_row);senses=np.delete(senses,leaving_row)
        elif leaving_row is not None:
            T=T.copy();senses=senses.copy();T[leaving_row]=index;senses[leaving_row]=new_sense
        else:
            S=np.r_[S,entering_col];T=np.r_[T,index];senses=np.r_[senses,new_sense]
        if len(S)>max_basis:
            status='face_basis_resource_limit';break
    return dict(status=status,x=None,dual=None,seconds=perf_counter()-start,
                iterations=len(records),metadata=dict(records=records,
                    full_unrestricted_certificate=False,
                    last_diagnostic=None if last is None else last[2]))
