"""QUADRO with certified max-norm scatter and the archived tuning path at p=400."""
import os

from correlated200.quadro_path import install as install_solver
from correlated400.clime_columns import clime_precision
from correlated400 import quadro_anderson, quadro_projection


def install(rank):
    install_solver(rank)
    rank._clime_precision = clime_precision
    if quadro_projection.LIBRARY.is_file():
        solver = os.environ.get("SSQDA_QUADRO_PROJECTION", "anderson")
        if solver not in ("anderson", "original"):
            raise ValueError(f"Unknown QUADRO projection solver: {solver}")
        rank._psd_maxnorm_projection = (quadro_projection.project if solver == "original"
                                        else quadro_anderson.project)
