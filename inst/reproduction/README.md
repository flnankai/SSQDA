# Reproducing the SSQDA studies

Use this directory as the working directory. A checkout of the repository
contains it under `inst/reproduction`. After installation, the R command
`SSQDA::ssqda_scripts("ssqda-study")` makes a writable copy at `ssqda-study`.

## Environment

Use Python 3.12 in a fresh environment and a C99/C11 compiler. A Windows
installation of Rtools supplies GCC. If it is outside the search path, set
`CC` to its full path. The DAP script checks the original source before
building the authors' kernel. The other build compiles the two optional
numerical kernels. Compile locally on each platform.

```sh
python -m pip install -r requirements.txt
python engine/sources_sparse/dap_core/build.py
python simulation/build.py
```

## Simulations

Run all 27 settings or specify one setting. The full computation is
expensive. A completed block is saved in its setting's SQLite database,
and the same command resumes a partial run.

```sh
python simulation/run.py --workers 4
```

For one setting, for example, use

```sh
python simulation/run.py --model 1 --p 100 --law normal --workers 4
```

The [simulation guide](simulation/README.md) gives the paper-to-script
mapping, replication counts, selection rules, fixed inputs and output
formats. The supplied matrices allow the random sparse model to run
without MATLAB. Its source generator is included.

## ISOLET

Follow the [ISOLET guide](isolet/README.md) for the UCI download, `gzip`
and R dependencies. With the original `data/isolet.zip` in place, run

```sh
python isolet/isolet_data.py
python isolet/isolet_covariance.py
python isolet/isolet_cov_spatial.py
python isolet/classify.py --workers 4
Rscript isolet/ISOLET_normality_all240.R
```

The covariance scripts print their results. Classification and marginal
normality write to `results/`. Some fits have time limits, so hardware and
numerical backends can affect which candidates finish.

## Code layout

- `engine/` contains the four classifier modules, shared metrics,
  constrained solvers and validation-grid routines.
- `simulation/` contains the three generators, fitting paths, fixed inputs
  and drivers. Both studies share several numerical modules in this tree.
- `isolet/` contains extraction, training and validation routines, the
  held-out comparison, and the three diagnostic scripts.

Keep these directories together. See [third-party notices](THIRD_PARTY_NOTICES.txt)
for the DAP and TULIP credits.
