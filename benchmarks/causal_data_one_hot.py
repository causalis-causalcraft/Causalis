"""Compare construction time and memory for binary and one-hot data contracts.

Run from the repo root with .venv/bin/python benchmarks/causal_data_one_hot.py.
Use --binary-only to measure a revision predating one-hot support in CausalData.
The time is a median of five constructions; a separate call measures peak
traced allocations (including the result, excluding input generation).
"""

import argparse
import gc
from functools import partial
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData, MultiCausalData


def measure(build, repeats):
    elapsed = []
    for _ in range(repeats):
        gc.collect()
        start = perf_counter()
        data = build()
        elapsed.append(perf_counter() - start)
        del data

    gc.collect()
    tracemalloc.start()
    try:
        data = build()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    retained = data.df.memory_usage(index=True, deep=True).sum()
    return median(elapsed) * 1000, peak / 2**20, retained / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--binary-only", action="store_true")
    args = parser.parse_args()
    if args.rows < 15 or args.repeats < 1:
        parser.error("require rows >= 15 and repeats >= 1")

    rng = np.random.default_rng(42)
    features = [f"x{i}" for i in range(8)]
    numeric = {name: rng.normal(size=args.rows) for name in ["y", *features]}
    print(f"rows={args.rows}, features=8, repeats={args.repeats}, pandas={pd.__version__}")
    print(f"{'contract':<17} {'columns':>7} {'median_ms':>10} {'peak_MiB':>10} {'df_MiB':>10}")
    for width in ((1,) if args.binary_only else (1, 3, 15)):
        names = [f"d{i}" for i in range(width)]
        labels = rng.permutation(np.arange(args.rows) % max(width, 2))
        indicators = {name: (labels == i).astype(np.int8) for i, name in enumerate(names)}
        df = pd.DataFrame({**numeric, **indicators})
        kwargs = dict(df=df, outcome="y", confounders=features)
        if width == 1:
            kwargs["treatment"] = names[0]
            contracts = [CausalData]
        else:
            kwargs.update(treatment_names=names, control_treatment=names[0])
            contracts = [MultiCausalData, CausalData]
        for contract in contracts:
            ms, peak, retained = measure(partial(contract.from_df, **kwargs), args.repeats)
            print(f"{contract.__name__:<17} {width:7} {ms:10.3f} {peak:10.2f} {retained:10.2f}")


if __name__ == "__main__":
    main()
