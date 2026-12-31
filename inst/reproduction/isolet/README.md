# ISOLET speech classification

These scripts reproduce the real-data section on spoken M and N using the
[UCI ISOLET data](https://archive.ics.uci.edu/dataset/54/isolet). All commands
below assume the working directory is a writable copy of `inst/reproduction`
with its `engine`, `simulation` and `isolet` directories together. The data and
analysis outputs are separate from the R package sources.

## Prepare the input

1. Install the Python dependencies and compile the DAP routine used for the
   classification comparison. A C99 compiler is needed for that routine.
   The R analyses use `Rscript`, `data.table` and `HDElliptical` version 0.1.3.
2. Download the [UCI ISOLET archive](https://archive.ics.uci.edu/static/public/54/isolet.zip)
   and place the original `isolet.zip` in `data/`. You can set the environment
   variable `ISOLET_DATA` to another input directory.
3. Extract the two official files with the last command below, which requires
   `gzip` on the system path for the Unix-compressed `.Z` members. You may also
   supply `isolet1+2+3+4.data` and `isolet5.data` directly and skip extraction.
   Preserve the original bytes and row order. The loader checks the file hashes.

```sh
python -m pip install -r requirements.txt
python engine/sources_sparse/dap_core/build.py
python isolet/isolet_data.py
```

Install the R dependencies for the two diagnostic scripts from R. The
[CRAN mirror snapshot](https://github.com/cran/HDElliptical/commit/7fa5c2878b58d9ed5a63fe371366756306d0ffa7)
pins the spatial-sign test to the study version.

```r
install.packages(c("data.table", "remotes"))
remotes::install_github("cran/HDElliptical@7fa5c2878b58d9ed5a63fe371366756306d0ffa7",
                        upgrade = "never")
```

## Compare class covariances

```sh
python isolet/isolet_covariance.py
python isolet/isolet_cov_spatial.py
```

The first command prints the paired-speaker test and the sensitivity analysis
as JSON. It uses the first 60 training speakers for the main test and all 120
for the sensitivity analysis. The matching routine uses the 24 letters outside
M and N to check the order of the later recordings. The pairing seed is
20261124. The 99,999 Rademacher draws use seed 20261125 and fixed batches.

The second command prints the spatial-sign test on 617 features. It uses seed
20261124 to assign disjoint sets of 30 speakers to each letter and select one
recording per speaker. It calls `HDElliptical::cheng_sscm_equality_test` with
`strict = TRUE`. Use `--rscript` to specify the Rscript executable if needed.

## Reproduce the classification table

```sh
python isolet/classify.py --workers 4 --output results
```

The loader keeps all 617 features and uses N as the positive class.
Four contiguous validation blocks each contain 60 recordings per letter.
The final two blocks share speakers. Standardization uses the fitting rows
of each split. The official test file contains recordings from separate
speakers and supplies 59 M and 60 N observations.

The command evaluates the 22 methods considered in the paper. For each
tuned method, the script orders candidates that fit every fold by total
validation errors, preserves grid order for ties and takes the first
successful full-training refit. The SSQDA path in `direct.py` requires a
nonzero quadratic term and uses the original two-stage evaluation of the
8 by 18 grid. It retains the 30 initial validation scores when adding the
114 remaining candidates. The selected parameters are determined by the
training data. The direct comparison rules use the original coarser grid.
The script checks the classwise CLIME constraint before the full QUADRO fit.

* `isolet_classification.csv` contains the error rate, specificity, sensitivity
  and Matthews correlation coefficient for each method that produced predictions.
* `isolet_classification.json` records all methods, including fold losses,
  grid eligibility, selected candidates and any failed fits.

The original limits of 65 seconds per nontrivial direct quadratic path point and
54 seconds per DA-QDA path are retained. Processor speed and concurrent load
can affect which candidates finish within these limits.

## Check marginal normality

```sh
Rscript isolet/ISOLET_normality_all240.R
```

The script performs the Shapiro-Wilk test on each of 617 features using
all 240 training records per letter. It prints the proportions below the
nominal 5% threshold and writes `results/ISOLET_normality_all240_pvalues.csv`.
Its optional arguments are the training file path and output directory, in
that order.
