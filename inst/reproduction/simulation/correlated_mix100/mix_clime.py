"""Reuse a ranged-row simplex basis across QUADRO's CLIME precision columns."""
import numpy as np
from scipy.optimize._highspy import _core as highs
import fast_methods as original


def clime_precision(covariance, penalty):
    """Use the archived solver unless the full column LP certifies a unique optimum."""
    p = len(covariance)
    indices = np.arange(p, dtype=np.int32)
    lp = highs._Highs()
    for setting, value in (("output_flag", False), ("threads", 1), ("presolve", "off"),
                           ("solver", "simplex"), ("primal_feasibility_tolerance", 1.e-9),
                           ("dual_feasibility_tolerance", 1.e-9)):
        lp.setOptionValue(setting, value)
    lp.addRows(p, np.full(p, -penalty), np.full(p, penalty), 0,
               np.zeros(p+1, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
    # x = u-v, u,v >= 0. Each column j uses the same matrix and objective.
    n = 2*p
    matrix = np.vstack((covariance.T, -covariance.T))
    lp.addCols(n, np.ones(n), np.zeros(n), np.full(n, np.inf), n*p,
               np.arange(n+1, dtype=np.int32)*p, np.tile(indices, n), matrix.ravel())
    precision = np.empty((p,p))
    routes, iterations, max_violation = {"certified_ranged": 0}, 0, 0.
    for j in range(p):
        target = np.zeros(p)
        target[j] = 1.
        if j:
            lp.changeRowBounds(j-1, -penalty, penalty)
        lp.changeRowBounds(j, 1.-penalty, 1.+penalty)
        lp.run()
        route = "certified_ranged"
        accepted = False
        if lp.getModelStatus() == highs.HighsModelStatus.kOptimal:
            sol = lp.getSolution()
            split = np.asarray(sol.col_value)
            coef = split[:p]-split[p:]
            accepted = original._certified_unique(covariance, target, penalty, coef, np.asarray(sol.row_dual))
            iterations += int(lp.getInfo().simplex_iteration_count)
        if not accepted:
            coef, extra, route = original._clime_column(covariance, target, j, penalty, indices)
            iterations += extra
        precision[:,j] = coef
        routes[route] = routes.get(route, 0) + 1
        max_violation = max(max_violation, float(np.max(np.abs(covariance@coef-target))-penalty))
    if max_violation > 2.e-7:
        raise ArithmeticError("CLIME column fails the archived feasibility check")
    out = np.where(np.abs(precision) <= np.abs(precision.T), precision, precision.T)
    return (out+out.T)/2., dict(lambda_value=float(penalty), columns=p, lp_iterations=iterations,
                                max_column_constraint_violation=max_violation, certified_column_routes=routes)
