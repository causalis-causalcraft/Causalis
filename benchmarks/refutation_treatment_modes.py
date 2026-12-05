"""Time score and balance diagnostics on the same fitted 3- and 15-arm designs.

Run with the repository Python. To measure a checkout from before the merge,
set PYTHONPATH to that checkout and pass --legacy.
"""

import argparse
import gc
from statistics import median
from time import perf_counter
import tracemalloc

from sklearn.dummy import DummyClassifier, DummyRegressor
from threadpoolctl import threadpool_limits

from irm_treatment_modes import build


def measure(operation, data, estimate, repeats):
    operation(data, estimate)
    elapsed = []
    for _ in range(repeats):
        gc.collect()
        start = perf_counter()
        operation(data, estimate)
        elapsed.append(perf_counter() - start)
    gc.collect()
    tracemalloc.start()
    try:
        operation(data, estimate)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return 1000 * median(elapsed), peak / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    if args.rows < 45 or args.repeats < 1:
        parser.error("require rows >= 45 and repeats >= 1")
    if args.legacy:
        from causalis.scenarios.multi_unconfoundedness import refutation
    else:
        from causalis.scenarios.unconfoundedness import refutation
    print(f"rows={args.rows}, features=8, folds=3, repeats={args.repeats}", flush=True)
    with threadpool_limits(limits=1):
        for width in (3, 15):
            data, estimator = build(width, args.rows, args.legacy)
            model = estimator(
                data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="prior"),
                n_folds=3, n_jobs=1, random_state=42, store_diagnostics=True,
            ).fit()
            for score in ("ATE", "ATTE"):
                estimate = model.estimate(score=score)
                for name, operation in (("balance", refutation.run_unconfoundedness_diagnostics),
                                        ("score", refutation.run_score_diagnostics)):
                    ms, peak = measure(operation, data, estimate, args.repeats)
                    print(f"{width:2d} {score:4s} {name:7s} {ms:7.2f} ms  {peak:6.2f} MiB", flush=True)


if __name__ == "__main__":
    main()
