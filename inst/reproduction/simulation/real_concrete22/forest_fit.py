"""Exact fold and tree bounds for the six archived random-forest candidates."""
import time

import numpy as np


def _bounded_fold(module, params, xf, yf, xv, yv, seed, reject_at):
    """Count mistakes or certify that at least reject_at mistakes must occur."""
    total = params["n_estimators"]
    model = module.RandomForestClassifier(**params, n_jobs=1, random_state=seed,
                                          warm_start=True)
    margin = np.zeros(len(yv))
    polarity = np.where(yv == 0, 1., -1.)
    validation = np.asarray(xv, dtype=np.float32)
    offset = 0
    for size in (160, 215, 255, total):
        # sklearn advances past existing tree seeds on a warm start, producing
        # exactly the same trees as its ordinary one-shot random forest.
        model.set_params(n_estimators=size)
        model.fit(xf, yf)
        if size == total:
            return int(np.count_nonzero(model.predict(xv) != yv)), size
        for tree in model.estimators_[offset:size]:
            probability = tree.predict_proba(validation, check_input=False)
            margin += (probability[:, 1] - probability[:, 0]) * polarity
        # Per-tree wrong-class minus true-class probability is at most one
        # in magnitude. The margin tolerance leaves all voting ties unresolved.
        guaranteed_mistakes = np.count_nonzero(margin > (total-size) + 1e-8)
        if guaranteed_mistakes >= reject_at:
            return int(guaranteed_mistakes), size
        offset = size


def fit_rf(module, methods, x, y, folds, seed, options):
    if tuple(methods) != ("Random-Forest",):
        raise ValueError("This routine handles the original random forest only")
    method = methods[0]
    start = time.perf_counter()
    specs = module.candidates(method)
    if len(specs) != 6 or any(params["n_estimators"] != 300 for _, params in specs):
        raise ValueError("Unexpected archived random-forest grid")
    cases = [(x[tr], y[tr], x[va], y[va]) for tr, va in folds]
    # Evaluate inexpensive feature counts first. Original grid index is always
    # the secondary criterion, regardless of the order of computational work.
    order = sorted(range(len(specs)), key=lambda k: (
        0 if specs[k][1]["max_features"] == "sqrt" else specs[k][1]["max_features"],
        specs[k][1]["min_samples_leaf"]))
    winner = None
    winning_folds = None
    pruned = 0
    tree_count = 0
    for candidate in order:
        cid, params = specs[candidate]
        fold_order = (range(len(folds)) if winning_folds is None else
                      np.argsort(-np.asarray(winning_folds), kind="stable"))
        scores = [0]*len(folds)
        errors = 0
        rejected = False
        built = 0
        for fold in fold_order:
            xf, yf, xv, yv = cases[fold]
            fold_seed = (seed + 1009*int(fold)) % (2**32-1)
            if winner is not None:
                # Equal errors survive exactly when the candidate occurs
                # earlier than the incumbent in the archived candidate list.
                reject_at = winner[0] + int(candidate < winner[1]) - errors
                if reject_at <= 0:
                    rejected = True
                    break
            if winner is not None and reject_at <= winning_folds[fold] + 6:
                mistakes, trees = _bounded_fold(module, params, xf, yf, xv, yv,
                                                 fold_seed, reject_at)
            else:
                record, = module.fit_path(xf, yf, method, fold_seed,
                                          config=options, selected_id=cid)
                if record["status"] != "ok":
                    raise RuntimeError((cid, record["status"]))
                mistakes = int(np.count_nonzero(record["model"].predict(xv) != yv))
                trees = params["n_estimators"]
            tree_count += trees
            built += trees
            scores[fold] = mistakes
            errors += mistakes
            if winner is not None and (errors, candidate) >= winner:
                rejected = True
                break
        if rejected:
            pruned += int(built < params["n_estimators"] * len(folds))
        else:
            winner = (errors, candidate)
            winning_folds = scores
    cid = specs[winner[1]][0]
    record, = module.fit_path(x, y, method, seed, config=options, selected_id=cid)
    if record["status"] != "ok":
        raise RuntimeError((cid, record["status"]))
    row = dict(method=method, status="ok", selected_candidate=cid,
               selected_params=record["params"], cv_error=winner[0]/len(y),
               cv_candidate_count=len(specs), cv_invalid_candidates=0,
               cv_bound_pruned_candidates=pruned, cv_selection_certified=True,
               cv_trees_built=tree_count, elapsed_fit_seconds=time.perf_counter()-start)
    return [(row, record["model"])]
