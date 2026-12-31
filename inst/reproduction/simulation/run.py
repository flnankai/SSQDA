"""Reproduce the three simulation models and the supplemental comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import csv
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(path) for path in (HERE, HERE.parent / "engine", HERE / "moderate100",
                                       HERE / "real_concrete22", HERE / "correlated200")]
from run_simulation import METHODS, METRICS

MODELS = (1, 2, 3)
DIMENSIONS = (100, 200, 400)
LAWS = ("normal", "t3", "mixture")
BATCH = 100
EXTENSION_OFFSET = 1900
EXTENSION_SIZE = 900
ROBUST = ("MCD-LDA", "MCD-QDA", "S-LDA", "S-QDA")


def sequential(number, p, law):
    return number == 2 and p == 400 and law in ("t3", "mixture")


def seed_id(slot, attempt):
    # The extension used a disjoint block of 900 fresh draws for each attempt.
    if slot >= BATCH:
        return EXTENSION_OFFSET + slot - BATCH + EXTENSION_SIZE * attempt
    return slot + BATCH * attempt


def initialize(number, p, law):
    """Bind one population to each worker, keeping caches private to a setting."""
    global design, scenario
    if number == 1:
        import model1 as design
        design.P = p
        design.repair_singular_beta = p >= 200
        scenario = f"ar60_{law}"
    elif number == 2:
        import model2 as design
        design.P = p
        design.repair_singular_beta = p >= 200
        scenario = f"banded_{law}"
    else:
        from model3 import Population
        design = Population(p)
        scenario = f"model3_{p}_{law}"


def fit_block(number, slot, family, methods):
    """Repeat only affected classifiers after a numerical failure."""
    from fitting import draw
    if number == 1 or (number == 3 and design.P == 100 and scenario.endswith(("_t3", "_mixture"))):
        max_extra = 0
    elif number == 3:
        max_extra = 3
    else:
        max_extra = None
    result = []
    attempt = 0
    while methods:
        rep = seed_id(slot, attempt) if number == 2 else slot + attempt * BATCH
        if (number == 2 and slot < BATCH and rep >= EXTENSION_OFFSET
                and design.P == 400 and scenario.endswith(("_t3", "_mixture"))):
            raise ArithmeticError("A replacement seed would overlap the extension")
        retry = []
        for row in draw(design, number, scenario, rep, family, methods):
            if row["status"] not in ("ok", "matrix_iteration_limit", "solver_unresolved"):
                raise RuntimeError(row)
            if row["status"] != "ok":
                if number == 1:
                    raise ArithmeticError((scenario, rep, row))
                if max_extra is None or attempt < max_extra:
                    retry.append(row["method"])
                    continue
            result.append((slot, rep, row["method"], json.dumps(row, allow_nan=False)))
        methods = tuple(retry)
        attempt += 1
    return result


def jobs(db, number, p, start, stop):
    from fitting import BLOCKS, DIRECT
    done = set(db.execute("SELECT slot, method FROM fits WHERE slot >= ? AND slot < ?", (start, stop)))
    for slot in range(start, stop):
        for family, blocks in BLOCKS.items():
            for group in blocks:
                todo = tuple(m for m in group if (p == 100 or m not in ROBUST) and (slot, m) not in done)
                if not todo:
                    continue
                if number == 2 and slot >= BATCH and group not in DIRECT.values():
                    for method in todo:
                        yield number, slot, family, (method,)
                else:
                    yield number, slot, family, todo


def cumulative(db, stop, methods):
    scores = {m: [] for m in methods}
    for method, raw in db.execute("SELECT method, payload FROM fits WHERE slot < ? ORDER BY slot", (stop,)):
        row = json.loads(raw)
        if row["status"] == "ok":
            scores[method].append(row)
    return scores


def stop_extension(scores, count):
    if not all(len(rows) == count for rows in scores.values()):
        raise ValueError("A sequential comparison requires complete classifier batches")
    mistakes = {m: sum(row["fp"] + row["fn"] for row in rows) for m, rows in scores.items()}
    return mistakes["SSQDA-Huber"] == min(mistakes.values())


def write_summary(path, scores, number, p, law):
    names = [name for k in METRICS for name in (k, k + "_sd")]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "p", "distribution", "method", "replications", *names])
        for method, rows in scores.items():
            if not rows:
                continue
            line = [number, p, law, "SSQDA" if method == "SSQDA-Huber" else method, len(rows)]
            for key in METRICS:
                values = [row[key] for row in rows]
                line.extend((statistics.mean(values), statistics.stdev(values) if len(rows) > 1 else ""))
            writer.writerow(line)


def run_setting(directory, workers, number, p, law, limit):
    extension = sequential(number, p, law)
    stop = limit if limit is not None else (1000 if extension else BATCH)
    methods = [m for m in METHODS if p == 100 or m not in ROBUST]
    name = f"model{number}_p{p}_{law}"
    print(name, flush=True)
    with closing(sqlite3.connect(directory / (name + ".sqlite"))) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS fits (
            slot INTEGER, seed_id INTEGER, method TEXT, payload TEXT,
            PRIMARY KEY (slot, method)) WITHOUT ROWID""")
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize, initargs=(number, p, law)) as pool:
            for start in range(0, stop, BATCH):
                end = min(start + BATCH, stop)
                tasks = [pool.submit(fit_block, *job) for job in jobs(db, number, p, start, end)]
                for future in as_completed(tasks):
                    with db:
                        db.executemany("INSERT INTO fits VALUES (?, ?, ?, ?)", future.result())
                scores = cumulative(db, end, methods)
                write_summary(directory / (name + ".csv"), scores, number, p, law)
                print(f"  {end} replications complete", flush=True)
                if extension and end % BATCH == 0 and stop_extension(scores, end):
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=int, choices=MODELS)
    parser.add_argument("--p", type=int, choices=DIMENSIONS)
    parser.add_argument("--law", choices=LAWS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("simulation-results"))
    parser.add_argument("--reps", type=int, help="Optional replication limit for the chosen settings")
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use a positive worker count (at most 61 on Windows).")
    settings = list(product([args.model] if args.model else MODELS,
                            [args.p] if args.p else DIMENSIONS, [args.law] if args.law else LAWS))
    for number, p, law in settings:
        maximum = 1000 if number == 1 or sequential(number, p, law) else BATCH
        if args.reps is not None and not 1 <= args.reps <= maximum:
            parser.error(f"--reps must be in 1..{maximum} for model {number}, p={p}, {law}")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    for number, p, law in settings:
        run_setting(args.output, args.workers, number, p, law, args.reps)


if __name__ == "__main__":
    main()
