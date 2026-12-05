"""Counts of observations without a nearby opposite-arm score within each group."""

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import pandas as pd


def validate_confounder_bins(n_bins: int) -> int:
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("confounder_bins must be an integer of at least 2.")
    return int(n_bins)


def empty_problem_groups() -> pd.DataFrame:
    count_columns = ["n_treated", "n_control", "unsupported_treated", "unsupported_control", "unsupported_n"]
    table = pd.DataFrame(columns=count_columns, dtype=np.int64)
    table.insert(0, "group", pd.Series(dtype=object))
    table.insert(0, "confounder", pd.Series(dtype=object))
    return table


def _confounder_groups(values: pd.Series, n_bins: int) -> pd.Series:
    """Keep up to ten observed levels, otherwise form equal-frequency intervals."""
    if values.nunique() <= 10:
        return values

    # Use observed order statistics. Interpolating through float64 can merge
    # distinct large integer values, and ties must stay in the same interval.
    missing = values.isna().to_numpy()
    observed = values[~missing] if missing.any() else values
    x = observed.to_numpy()
    ordered = np.sort(x)
    n = len(ordered)
    q = min(n_bins, n)
    ranks = (np.arange(1, q) * n - 1) // q
    cutoffs = np.unique(ordered[ranks])
    cutoffs = cutoffs[cutoffs < ordered[-1]]
    if not cutoffs.size:
        # All interior quantiles landed on a tied maximum. Keep that level
        # separate so the observed lower tail still receives its own check.
        first_max = np.searchsorted(ordered, ordered[-1], side="left")
        cutoffs = ordered[first_max - 1:first_max]
    starts = np.searchsorted(ordered, cutoffs, side="right")
    lower, upper = ordered[np.r_[0, starts]], ordered[np.r_[starts - 1, n - 1]]
    if lower.dtype == np.float16:
        # pandas interval endpoints support float32 and wider.
        lower, upper = lower.astype(np.float32), upper.astype(np.float32)
    intervals = pd.IntervalIndex.from_arrays(lower, upper, closed="both")
    codes = np.searchsorted(cutoffs, x, side="left")
    if len(x) != len(values):
        complete = np.full(len(values), -1, dtype=np.intp)
        complete[~missing] = codes
        codes = complete
    groups = pd.Categorical.from_codes(codes, categories=intervals, ordered=True)
    return pd.Series(groups, index=values.index, name=values.name)


class SortedSupportSample(NamedTuple):
    """Score order and global caliper shared by all groupings of one estimate."""

    order: np.ndarray
    logits: np.ndarray
    treated: np.ndarray
    caliper: float
    score: str

    def by_group(self, groups: pd.Series) -> pd.DataFrame:
        codes, labels = pd.factorize(groups, sort=False, use_na_sentinel=False)
        if len(labels) <= np.iinfo(np.int32).max:
            codes = codes.astype(np.int32, copy=False)
        return grouped_support_table(
            self.logits, self.treated, codes[self.order], labels, self.caliper, self.score
        )

    def problem_groups(self, confounders: Iterable[pd.Series], n_bins: int) -> pd.DataFrame:
        problems = []
        for values in confounders:
            table = self.by_group(_confounder_groups(values, n_bins))
            found = table.loc[table["unsupported_n"] > 0].copy()
            if not found.empty:
                # The combined column contains both exact numeric levels and intervals.
                found["group"] = found["group"].astype(object)
                found.insert(0, "confounder", values.name)
                problems.append(found)
        if problems:
            return pd.concat(problems, ignore_index=True)
        return empty_problem_groups()


def _counts_from_runs(logits, treated, codes, caliper):
    # A stable sort preserves score order inside every group.
    order = np.argsort(codes, kind="stable")
    groups = codes[order]
    arms = treated[order]
    scores = logits[order]
    new_run = (groups[1:] != groups[:-1]) | (arms[1:] != arms[:-1])
    starts = np.r_[0, np.flatnonzero(new_run) + 1]
    lengths = np.diff(starts, append=scores.size)
    same_group = groups[starts[1:]] == groups[starts[:-1]]

    # Within a run of one arm, the closest opposite-arm row is immediately
    # before or after the run. Group boundaries have no neighbor on that side.
    left = np.r_[-np.inf, np.where(same_group, scores[starts[1:] - 1], -np.inf)]
    right = np.r_[np.where(same_group, scores[starts[1:]], np.inf), np.inf]
    unsupported = (scores - np.repeat(left, lengths)) > caliper
    unsupported &= (np.repeat(right, lengths) - scores) > caliper

    group_starts = starts[np.r_[True, ~same_group]]
    n_treated = np.add.reduceat(arms, group_starts, dtype=np.int64)
    n_control = np.diff(group_starts, append=scores.size) - n_treated
    missed_treated = np.add.reduceat(unsupported & arms, group_starts, dtype=np.int64)
    missed_control = np.add.reduceat(unsupported & ~arms, group_starts, dtype=np.int64)
    return n_treated, n_control, missed_treated, missed_control


def _counts_from_levels(logits, treated, codes, n_groups, caliper, changed):
    starts = np.r_[0, np.flatnonzero(changed) + 1]
    levels = logits[starts]
    n_levels = levels.size
    lengths = np.diff(starts, append=logits.size)
    cells = np.multiply(codes, n_levels, dtype=np.intp)
    cells += np.repeat(np.arange(n_levels), lengths)
    shape = (n_groups, n_levels)
    n_cells = n_groups * n_levels
    treated_counts = np.bincount(cells[treated], minlength=n_cells).reshape(shape)
    control_counts = np.bincount(cells[~treated], minlength=n_cells).reshape(shape)

    # Compute inclusive caliper bounds using the original score differences.
    # Adding the caliper to a score can round differently at a boundary.
    near = np.abs(levels[:, None] - levels) <= caliper
    lower = near.argmax(axis=1)
    upper = n_levels - near[:, ::-1].argmax(axis=1)

    def unsupported_counts(source, opposite):
        if np.all(upper - lower == 1):
            return np.sum(source, axis=1, where=opposite == 0)
        # A local interval has an opposite-arm observation exactly when the
        # count of occupied levels increases between its endpoints.
        occupied = np.empty((n_groups, n_levels + 1), dtype=np.int16)
        occupied[:, 0] = 0
        np.cumsum(opposite > 0, axis=1, dtype=np.int16, out=occupied[:, 1:])
        return np.sum(source, axis=1, where=occupied[:, upper] == occupied[:, lower])

    return (
        treated_counts.sum(axis=1),
        control_counts.sum(axis=1),
        unsupported_counts(treated_counts, control_counts),
        unsupported_counts(control_counts, treated_counts),
    )


def grouped_support_table(
    logits_sorted: np.ndarray,
    treated_sorted: np.ndarray,
    codes_sorted: np.ndarray,
    labels: pd.Index,
    caliper: float,
    score: str,
) -> pd.DataFrame:
    """Compare scores within each group using the supplied global logit caliper.

    The three input arrays share ascending logit order. Integer group codes
    index into `labels`, whose order is preserved in the resulting table.
    """
    n_groups = len(labels)
    n = logits_sorted.size
    if n_groups == n:
        # There is exactly one row for each observed label.
        treated = np.empty(n_groups, dtype=np.uint8)
        treated[codes_sorted] = treated_sorted
        control = 1 - treated
        counts = treated, control, treated, control
    else:
        changed = logits_sorted[1:] != logits_sorted[:-1]
        n_levels = 1 + np.count_nonzero(changed)
        if n_levels <= 128 and n_levels * n_groups <= n:
            counts = _counts_from_levels(
                logits_sorted, treated_sorted, codes_sorted, n_groups, caliper, changed
            )
        else:
            counts = _counts_from_runs(
                logits_sorted, treated_sorted, codes_sorted, caliper
            )
    n_treated, n_control, unsupported_treated, unsupported_control = counts
    unsupported_n = (
        unsupported_treated
        if score == "ATTE"
        else unsupported_treated + unsupported_control
    )
    return pd.DataFrame(
        {
            "group": labels.array,
            "n_treated": n_treated,
            "n_control": n_control,
            "unsupported_treated": unsupported_treated,
            "unsupported_control": unsupported_control,
            "unsupported_n": unsupported_n,
        }
    )
