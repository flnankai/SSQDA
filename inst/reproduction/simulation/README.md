# Simulation study

Run the commands from a writable copy of `inst/reproduction`, with the
`engine` and `simulation` directories together. The original experiments used
Python 3.12. Install the pinned dependencies in a fresh environment. The
linear-programming routines use SciPy's bundled HiGHS interface.

```sh
python -m pip install -r requirements.txt
python engine/sources_sparse/dap_core/build.py
python simulation/build.py
```

The first build compiles the DAP authors' projection routine used in the
study. The second compiles the graph and QUADRO kernels. Use GCC or Clang,
or set `CC` to the compiler path. Both builds have Python fallbacks. Solver
timing, numerical libraries and the selected backends can affect which fits
finish within a budget.

## Run the experiments

To run all 27 settings, use

```sh
python simulation/run.py --workers 4 --output simulation-results
```

The full study is computationally intensive. The default is one worker.
Each worker uses single-threaded numerical libraries and holds its own
training matrices and solver state. To select a subset, specify any
combination of `--model`, `--p` and `--law`. Omitted options include all levels.

```sh
python simulation/run.py --model 1 --p 100 --law normal
python simulation/run.py --model 1 --p 400
python simulation/run.py --model 2 --law t3
python simulation/run.py --model 3 --law mixture
```

| Paper location | Generator | Dimensions | Sampling laws |
|---|---|---|---|
| Main simulation tables | `model1.py`, AR(1) correlation 0.6 | 100, 200 | All three |
| Appendix B, Model 1 | `model1.py` | 400 | All three |
| Appendix B, Model 2 | `model2.py`, banded precision | 100, 200, 400 | All three |
| Appendix B, Model 3 | `model3.py`, random sparse precision | 100, 200, 400 | All three |

The laws are Gaussian (`normal`), multivariate Student with three degrees of
freedom (`t3`) and the mixture normal distribution (`mixture`). The generators
use the archived, full-precision variance contrasts calibrated to Bayes
error 0.12. Their calibration functions are included for reference.
`precisions.mat` contains the original fixed inputs for Model 3. The
100-dimensional matrix uses the original two-stage diagonal shift, with the
last shift applied in `model3.py`. The MATLAB function `make_precisions.m`
records the generation procedure. MATLAB is unnecessary when using the
supplied inputs.

## Replications and selection

The original Model 1 drivers use 100 replications per setting. The optional
`--reps` argument accepts up to 1,000 for Model 1. Model 2 starts with 100
replications. At dimension 400 for `t3` and `mixture`, it continues in batches
of 100 until SSQDA attains or ties for the smallest cumulative test error,
up to 1,000. Both reported settings reached 1,000. Model 3 uses 100
replications. To run a shorter prefix, for example, append `--reps 1` and
specify a separate output directory.

The master seed is 2026110917. Each class supplies 200 training observations
and 5,000 independent test observations. The training sample, test sample,
five-fold stratification and solver seeds have distinct random streams.
Classifiers share the initial samples and folds. Within each fold, fitting
uses only the training portion. Candidates are ordered by total validation
mistakes, with original grid order breaking ties. The direct rules use the
seven quadratic and six linear multipliers in `../engine/methods_ssqda.py`.
`SSQDA-Huber` is the internal identifier of SSQDA.

`fitting.py` dispatches all 22 methods to the shared implementations and
the numerical routines in the subdirectories. The four classwise MCD and
S methods apply only at dimension 100. For Model 2, initial direct fits
use a graph limit of 10,000 iterations and require a certified grid
minimizer. Subsequent fits allow 100 iterations and select among candidates
that finish every fold and refit. The runner redraws only for affected
methods. Extension draws start at seed index 1900. For Model 3 the direct
paths use the 100-iteration limit. The extended Model 3 driver allows up to
three replacement draws for a failed fit. The original 100-dimensional
`t3` and `mixture` runs use their initial draws.

## Output

Each setting produces a CSV summary and a SQLite checkpoint under
`simulation-results` or the chosen `--output` directory. The CSV gives the
mean and sample standard deviation of test error, specificity, sensitivity
and Matthews correlation coefficient (MCC) over successful replications.
Class 2 is positive. MCC is set to zero if the denominator vanishes.
The SQLite `fits` table stores the replication slot, the actual draw index,
the method and the fit record, including the chosen candidate and confusion
counts for a successful fit.

Rerun the same command to resume from completed method blocks. Use a fresh
output directory if you change the numerical environment or the code.
