"""Time a cross-fit followed by ATE and ATTE estimation on prebuilt data.

Run .venv/bin/python benchmarks/irm_treatment_modes.py for unified IRM.
For a before/after comparison set PYTHONPATH to the old checkout and pass
--legacy. All modes use the same seeded arrays and single-threaded dummy
learners so the benchmark mostly measures estimator work.
"""

import argparse
import gc
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from threadpoolctl import threadpool_limits

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.scenarios.multi_unconfoundedness import MultiTreatmentIRM
from causalis.scenarios.unconfoundedness import IRM


def build(arms, rows, legacy):
    rng = np.random.default_rng(42)
    labels = rng.permutation(np.arange(rows) % max(2, arms))
    features = [f"x{i}" for i in range(8)]
    frame = pd.DataFrame(rng.normal(size=(rows, len(features))), columns=features)
    frame["y"] = 2.0 + frame["x0"] + labels / max(2, arms) + rng.normal(size=rows)
    roles = dict(outcome="y", confounders=features)
    if arms == 1:
        frame["d"] = labels.astype("int8")
        return CausalData.from_df(frame, treatment="d", **roles), IRM
    names = [f"d{i}" for i in range(arms)]
    for i, name in enumerate(names):
        frame[name] = (labels == i).astype("int8")
    contract = MultiCausalData if legacy else CausalData
    return (
        contract.from_df(frame, treatment_names=names, control_treatment=names[0], **roles),
        MultiTreatmentIRM if legacy else IRM,
    )


def run(data, estimator):
    model = estimator(
        data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="prior"), n_folds=3,
        n_jobs=1, random_state=42, store_diagnostics=False,
    ).fit()
    for score in ("ATE", "ATTE"):
        model.estimate(score=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    if args.rows < 45 or args.repeats < 1:
        parser.error("require rows >= 45 and repeats >= 1")
    print(f"rows={args.rows}, features=8, repeats={args.repeats}, folds=3", flush=True)
    with threadpool_limits(limits=1):
        for width in (1, 3, 15):
            data, estimator = build(width, args.rows, args.legacy)
            elapsed = []
            for _ in range(args.repeats):
                gc.collect()
                start = perf_counter()
                run(data, estimator)
                elapsed.append(perf_counter() - start)
            gc.collect()
            tracemalloc.start()
            try:
                run(data, estimator)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            print(f"{estimator.__name__} columns={width}: {1000 * median(elapsed):.2f} ms, "
                  f"{peak / 2**20:.2f} MiB peak", flush=True)


if __name__ == "__main__":
    main()
