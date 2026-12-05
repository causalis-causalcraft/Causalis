"""Counts of rows lacking an opposite-arm neighbor on the fitted logit scale."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from causalis.scenarios.unconfoundedness.refutation import run_overlap_diagnostics
from tests.refutation._overlap_test_utils import make_overlap_data_and_estimate
from tests.refutation.test_multi_unconfoundedness_diagnostics import (
    _make_manual_estimate,
    _make_manual_multi_data,
)


COUNT_COLUMNS = [
    "group", "n_treated", "n_control", "unsupported_treated", "unsupported_control", "unsupported_n",
]


def _brute_unsupported(propensity, treated, groups):
    """Direct all-pairs oracle for small fixtures, in original row order."""
    z = logit(np.clip(propensity, 1e-8, 1 - 1e-8))
    pooled_ss = sum(((arm - arm.mean()) ** 2).sum() for arm in (z[treated], z[~treated]))
    caliper = 0.2 * np.sqrt(pooled_ss / (len(z) - 2))
    eligible = (treated[:, None] != treated) & (groups[:, None] == groups)
    close = np.abs(z[:, None] - z) <= caliper
    return ~np.any(eligible & close, axis=1)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("score", ["ATE", "ATTE"])
@pytest.mark.parametrize("grouped", [False, True])
def test_counts_match_direct_nearest_opposite_arm(seed, score, grouped):
    rng = np.random.default_rng(seed)
    n = 39
    treated = rng.permutation(np.arange(n) % 3 == 0)
    groups = rng.integers(0, 7, n) if grouped else np.zeros(n, dtype=int)
    m = np.round(rng.uniform(0.02, 0.98, n), 2)
    if seed == 0:
        m[:] = 0.5
    elif seed == 1:
        m[:4] = [0, 1e-10, 1 - 1e-10, 1]
    data, estimate = make_overlap_data_and_estimate(np.clip(m, 0.1, 0.9), treated)
    diag = estimate.diagnostic_data.model_copy(update={"m_hat_raw": m, "score": score})
    estimate = estimate.model_copy(update={"diagnostic_data": diag, "estimand": score})
    report = run_overlap_diagnostics(
        data, estimate, support_group=pd.Series(groups, index=data.df.index) if grouped else None,
    )

    missing = _brute_unsupported(m, treated, groups)
    target = np.ones(n, dtype=bool) if score == "ATE" else treated
    expected_n = np.count_nonzero(missing & target)
    assert report["unsupported_n"] == expected_n
    summary = report["summary"].set_index("metric")
    assert summary.index[summary.index.get_loc("support_rate") + 1] == "unsupported_n"
    assert summary.loc["unsupported_n", ["value", "flag"]].tolist() == [expected_n, "NA"]
    if grouped:
        expected = []
        for group in pd.unique(groups):
            in_group = groups == group
            expected.append([
                group, (in_group & treated).sum(), (in_group & ~treated).sum(),
                (in_group & treated & missing).sum(), (in_group & ~treated & missing).sum(),
                (in_group & target & missing).sum(),
            ])
        table = report["support_by_group"]
        assert list(table.columns) == COUNT_COLUMNS
        np.testing.assert_array_equal(table.to_numpy(), expected)
    else:
        assert "support_by_group" not in report


@pytest.mark.parametrize(("score", "expected"), [("ATE", 9), ("ATTE", 5)])
def test_pure_singleton_and_mixed_groups_leave_global_diagnostics_intact(score, expected):
    # All rows have the same logit, so same-arm-only groups are the sole gaps.
    d = np.array([1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1])
    groups = pd.Series(["mixed", "mixed", "T", "C", "T", "T", "C", "C", "solo C", "T", "solo T"])
    data, estimate = make_overlap_data_and_estimate(np.full(d.size, 0.5), d)
    estimate = estimate.model_copy(update={"estimand": score})
    baseline = run_overlap_diagnostics(data, estimate)
    grouped = run_overlap_diagnostics(data, estimate, support_group=groups)

    assert baseline["unsupported_n"] == 0
    assert grouped["unsupported_n"] == expected
    assert grouped["support_rate"] == 1
    for key in ["support_rate_treated", "support_rate_control", "support_caliper", "flags"]:
        assert grouped[key] == baseline[key]
    pd.testing.assert_frame_equal(
        grouped["summary"].query("metric != 'unsupported_n'"),
        baseline["summary"].query("metric != 'unsupported_n'"),
    )


def test_group_counts_follow_drop_and_finite_masks_and_combine_missing_labels():
    d = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    data, estimate = make_overlap_data_and_estimate(np.full(d.size, .5), d)
    data.df.index = pd.Index(np.arange(d.size)[::-1], name="id")
    groups = pd.Series(
        ["dropped", "B", None, "bad raw", "bad fitted", "A", "B", np.nan, pd.NA, "solo", "A", "B"],
        index=data.df.index,
    )
    keep = np.arange(d.size) != 0
    raw = np.full(d.size, .5)
    fitted = raw.copy()
    raw[3] = np.nan
    fitted[4] = np.inf
    diag = estimate.diagnostic_data.model_copy(update={
        "overlap_policy": "drop", "overlap_mask": keep,
        "m_hat_raw": raw[keep], "m_hat": fitted[keep], "d": d[keep],
    })
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    report = run_overlap_diagnostics(data, estimate, support_group=groups, return_summary=False)

    assert "summary" not in report
    assert report["unsupported_n"] == 1
    table = report["support_by_group"]
    assert table["group"].fillna("missing").tolist() == ["B", "missing", "A", "solo"]
    assert table[COUNT_COLUMNS[1:]].to_numpy().tolist() == [
        [2, 1, 0, 0, 0], [1, 2, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 0, 1],
    ]


def test_named_column_and_external_series_agree_and_require_original_alignment():
    data, estimate = make_overlap_data_and_estimate(np.full(20, .5), np.arange(20) % 2)
    series = data.df["x1"]
    by_name = run_overlap_diagnostics(data, estimate, support_group="x1")
    by_series = run_overlap_diagnostics(data, estimate, support_group=series)
    pd.testing.assert_frame_equal(by_name["support_by_group"], by_series["support_by_group"])
    assert by_name["unsupported_n"] == len(series)  # x1 identifies a single row.
    table = by_name["support_by_group"]
    table.loc[:, "unsupported_treated"] = 0
    assert table["n_treated"].sum() == by_name["n_treated"]
    with pytest.raises(ValueError, match="support_group"):
        run_overlap_diagnostics(data, estimate, support_group=series.iloc[::-1])
    with pytest.raises(ValueError, match="support_group"):
        run_overlap_diagnostics(data, estimate, support_group="absent")


def test_nullable_integer_group_labels_keep_their_exact_values():
    groups = pd.Series([2**60 + 1, 2**60 + 2, pd.NA] * 2, dtype="Int64")
    data, estimate = make_overlap_data_and_estimate(np.full(6, .5), [1, 1, 1, 0, 0, 0])
    table = run_overlap_diagnostics(data, estimate, support_group=groups)["support_by_group"]
    pd.testing.assert_series_equal(table["group"], groups.iloc[:3].rename("group"))


def test_many_strata_with_tied_logits():
    n_groups = 2049
    groups = np.tile(np.arange(n_groups), 2)
    # All members of even groups are controls; odd groups contain both arms.
    treated = (np.arange(groups.size) >= n_groups) & (groups % 2 == 1)
    m = 0.1 + 0.1 * (groups % 7)
    data, estimate = make_overlap_data_and_estimate(m, treated)
    report = run_overlap_diagnostics(data, estimate, support_group=pd.Series(groups))
    expected = 2 * (np.arange(n_groups) % 2 == 0)
    np.testing.assert_array_equal(report["support_by_group"]["unsupported_n"], expected)
    assert report["unsupported_n"] == expected.sum()


def test_grouping_preserves_global_rank_statistics_with_raw_ties_and_clipped_logits():
    m = np.array([4e-9, .8, .2, 1e-10, .2, .8, .8, .8, .7, .8, 4e-9, .1])
    d = np.array([1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
    data, estimate = make_overlap_data_and_estimate(np.clip(m, .01, .99), d)
    diag = estimate.diagnostic_data.model_copy(update={"m_hat_raw": m})
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    baseline = run_overlap_diagnostics(data, estimate)
    grouped = run_overlap_diagnostics(data, estimate, support_group=pd.Series(d))
    for metric in ("ks", "auc", "support_rate", "support_rate_treated", "support_rate_control", "support_caliper"):
        assert grouped[metric] == pytest.approx(baseline[metric], abs=1e-15, rel=0)


@pytest.mark.parametrize("groups", [[0] * 6, [0, 1, 2, 0, 1, 2]])
def test_distances_near_caliper_use_direct_subtraction(groups):
    # These differences are within a few ULPs of the pooled caliper. Adding
    # or subtracting the caliper from a logit can round to the other score.
    centers = -2 + np.array([-.1, 0, .1])
    m = expit(np.r_[centers, centers + .2 * .1])
    d = np.repeat([0, 1], 3)
    data, estimate = make_overlap_data_and_estimate(m, d)
    grouped = run_overlap_diagnostics(data, estimate, support_group=pd.Series(groups))
    gaps = np.abs(logit(m[:3]) - logit(m[3:]))
    expected = 2 * (gaps > grouped["support_caliper"])
    assert grouped["unsupported_n"] == expected.sum()


def test_one_hot_input_rejects_binary_support_group():
    d = np.eye(3)[np.arange(12) % 3]
    data = _make_manual_multi_data(d=d, treatment_names=["d0", "d1", "d2"])
    estimate = _make_manual_estimate(data=data, d=d, m_hat=np.full_like(d, 1 / 3))
    with pytest.raises(ValueError, match="binary|one.hot"):
        run_overlap_diagnostics(data, estimate, support_group=pd.Series(np.zeros(len(d))))
