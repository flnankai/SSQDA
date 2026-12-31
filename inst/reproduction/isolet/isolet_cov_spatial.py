"""Published Cheng et al. (2019) SSCM equality test, ISOLET training cohorts 1-2."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from isolet_data import SOURCES, _read


SEED = 20261124


def independent_samples():
    x, y, idx, labels = _read(*SOURCES[0])
    # Cohorts 1 and 2 consist of 60 consecutive A,A,B,B,...,Z,Z blocks.
    assert np.array_equal(labels[:3120].reshape(60, 52),
                          np.tile(np.repeat(np.arange(1, 27), 2), (60, 1)))
    subset = idx < 3120
    rows = x[subset].reshape(60, 2, 2, 617)
    assert np.array_equal(y[subset].reshape(60, 4), np.tile([0, 0, 1, 1], (60, 1)))
    rng = np.random.default_rng(SEED)
    orders = [30 * i + rng.permutation(30) for i in range(2)]
    selected = [np.concatenate([order[15*j:15*(j+1)] for order in orders]) for j in (0, 1)]
    assert len(np.unique(np.concatenate(selected))) == 60
    # Within each class, use the speaker order drawn above (first M, then N).
    return [rows[speakers, j, rng.integers(0, 2, len(speakers))]
            for j, speakers in enumerate(selected)]


R_TEST = """
library(HDElliptical)
if (as.character(packageVersion("HDElliptical")) != "0.1.3") stop("Use HDElliptical 0.1.3")
z <- as.matrix(read.table(file("stdin"), header = FALSE, sep = ","))
x <- z[seq_len(30), , drop = FALSE]
y <- z[30L + seq_len(30), , drop = FALSE]
test <- HDElliptical::cheng_sscm_equality_test(x, y, strict = TRUE)
cat(sprintf("%.17g %.17g %.17g", as.numeric(test$statistic), test$p.value,
            as.numeric(test$raw.statistic)))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default=shutil.which("Rscript"))
    args = parser.parse_args()
    if args.rscript is None:
        parser.error("Specify --rscript or place Rscript on PATH")
    x, y = independent_samples()
    with tempfile.TemporaryDirectory(prefix="ssqda_cheng_") as tmp:
        script = Path(tmp) / "run_cheng.R"
        script.write_text(R_TEST, encoding="utf-8")
        buf = io.StringIO()
        np.savetxt(buf, np.vstack([x, y]), delimiter=",", fmt="%.17g")
        proc = subprocess.run([args.rscript, "--vanilla", str(script)], input=buf.getvalue(),
                              capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"R exited with code {proc.returncode} {proc.stdout} {proc.stderr}")
        z, p_value, raw = map(float, proc.stdout.split())
    print(json.dumps(dict(seed=SEED, n_per_class=30, features=x.shape[1],
                          package="HDElliptical 0.1.3", z=z, p_value=p_value, T_raw=raw),
                     indent=2))


if __name__ == "__main__":
    main()
