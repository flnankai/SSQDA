"""QUADRO fits for a validation fold or full-data refit."""
import numpy as np


def _fit(rank, x, y, seed, config, choice=None):
    from correlated400 import quadro_anderson, quadro_projection
    def path():
        results = rank.fit_path(x,y,"QUADRO",seed,config=config,selected_id=choice)
        for item in results:
            if item["status"] != "ok":
                raise RuntimeError(("QUADRO",item["candidate_id"],item["status"]))
        return results
    installed = rank._psd_maxnorm_projection
    try:
        return path()
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        if installed is not quadro_anderson.project:
            raise
        # A different SDP minimizer under the original accuracy threshold can
        # affect conditioning of the downstream QP. Retry this entire fitting
        # sample with the archived pilot path before declaring a grid failure.
        rank._psd_maxnorm_projection = quadro_projection.project
        try:
            return path()
        finally:
            rank._psd_maxnorm_projection = installed
