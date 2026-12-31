# SSQDA

Spatial-sign based sparse quadratic discriminant analysis for high-dimensional
data. The R package estimates class centers with spatial medians and combines
spatial-sign scatter with a Huber estimate of each covariance trace. It fits
sparse quadratic and linear terms directly.

The accompanying code implements the simulation and ISOLET studies in
**Spatial-Sign based High Dimensional Sparse Quadratic Discriminant Analysis**
by Anqing Shen and Long Feng.

## Install

The classifier uses R 4.1 or newer and the standard `stats` package.

```r
install.packages("remotes")
remotes::install_github("flnankai/SSQDA")
```

## Fit and predict

Each row represents an observation. The first factor level is the reference
class. A single pair of relative penalties gives a fixed fit.

```r
library(SSQDA)

x <- rbind(c(0, 0), c(0, 1), c(1, 0), c(1, 1),
           c(3, 2), c(3, 4), c(5, 2), c(5, 4))
y <- rep(c("A", "B"), each = 4)
fit <- ssqda(x, y, c_D = 0.5, c_beta = 0.5)
new_x <- rbind(c(0, 1), c(4, 3))
predict(fit, new_x)
predict(fit, new_x, type = "score")
```

By default `ssqda(x, y)` selects penalties by stratified five-fold
cross-validation. For the small example above, supply two folds.

```r
cv <- ssqda(x, y, foldid = rep(1:2, 4))
print(cv)
cv$pairs[["B"]]$grid
```

For multiple classes, each fitted pair compares one class to the reference.
The reference score is zero. The class with the smallest score wins, with
ties going to the last such class in factor order. See `?ssqda` for prior
probabilities, within-fold standardization, tolerances and returned values.

## Reproduce the paper

The [replication directory](inst/reproduction/) includes the study drivers
and their numerical routines. These Python, C and R programs preserve the
study-specific fitting paths and time limits. The general R interface uses
its own constrained solver. Use the study drivers for the paper tables.

| Study | Entry point | Coverage |
| --- | --- | --- |
| [Main simulation tables](inst/reproduction/simulation/README.md) | `simulation/run.py --model 1` | AR(1) design at 100 and 200 predictors, plus the 400-predictor appendix |
| [Appendix B](inst/reproduction/simulation/README.md) | `simulation/run.py --model 2` and `--model 3` | Banded and random sparse precision matrices at all three dimensions |
| [ISOLET classification](inst/reproduction/isolet/README.md) | `isolet/classify.py` | Spoken M versus N, four-fold tuning and the official test speakers |
| [ISOLET diagnostics](inst/reproduction/isolet/README.md) | `isolet/isolet_covariance.py`, `isolet/isolet_cov_spatial.py`, `isolet/ISOLET_normality_all240.R` | Paired speakers, sensitivity analysis, spatial signs and marginal normality |

The 27 simulation settings cross three models, three dimensions and three
sampling laws (Gaussian, Student with three degrees of freedom and a mixture
normal distribution). The comparison covers 22 classifiers, with four
classwise robust scatter rules restricted to 100 predictors in simulations.
The ISOLET driver records the status of all 22 methods and reports metrics
for successful fits.

To copy the scripts from an installed package to a new writable directory,
run the following in R.

```r
ssqda_scripts("ssqda-study")
```

Follow the [setup and run instructions](inst/reproduction/README.md) from
that directory. The Model 3 matrices are included. Download the official
[ISOLET files](https://archive.ics.uci.edu/dataset/54/isolet) separately.
Installation and package examples do not launch any study.

## License

[GNU GPL version 2](COPYING). Third-party components retain their original
[licenses and credits](inst/reproduction/THIRD_PARTY_NOTICES.txt).
