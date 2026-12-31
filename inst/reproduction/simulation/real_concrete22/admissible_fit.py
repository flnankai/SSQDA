"""Training-only selection when a thresholded covariance has to be invertible."""
from collections import OrderedDict
import numpy as np


def fit(module, methods, x, y, folds, seed, options):
    method, = methods
    candidates = OrderedDict()
    for f, (train, validation) in enumerate(folds):
        path = module.fit_path(x[train], y[train], method, (seed+1009*f)%(2**32-1), config=options)
        for row in path:
            errors = candidates.setdefault(row["candidate_id"], [])
            if row["status"] == "ok":
                prediction = np.asarray(row["model"].predict(x[validation]))
                assert prediction.shape == y[validation].shape and np.all(np.isin(prediction,[0,1]))
                errors.append(int(np.count_nonzero(prediction != y[validation])))
    eligible = [name for name, errors in candidates.items() if len(errors) == len(folds)]
    # The stable sort preserves the original grid's tie-breaking rule.
    eligible.sort(key=lambda name: sum(candidates[name]))
    for i, name in enumerate(eligible):
        fitted, = module.fit_path(x, y, method, seed, config=options, selected_id=name)
        if fitted["status"] == "nonpositive_threshold_covariance":
            continue
        if fitted["status"] != "ok":
            raise RuntimeError((method, name, fitted["status"]))
        return [(dict(method=method, selected_candidate=name,
                      cv_error=sum(candidates[name])/len(y),
                      cv_invalid_candidates=len(candidates)-len(eligible)+i),
                 fitted["model"])]
    raise RuntimeError(f"No candidate for {method} is admissible on the training samples")
