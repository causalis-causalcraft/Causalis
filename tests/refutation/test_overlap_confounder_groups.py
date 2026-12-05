"""Public confounder scans for binary and one-hot propensity overlap."""
import numpy as np
import pandas as pd
import pytest

from causalis.data_contracts import CausalData
from causalis.scenarios.multi_unconfoundedness.refutation import (
    run_overlap_diagnostics as run_multi_overlap,
)
from causalis.scenarios.unconfoundedness.refutation import run_overlap_diagnostics
from tests.refutation._overlap_test_utils import make_overlap_data_and_estimate
from tests.refutation.test_multi_unconfoundedness_diagnostics import (
    _make_estimate,
    _make_manual_estimate,
    _make_multi_causal_data,
)


PROBLEM_COLUMNS = [
    "confounder", "group", "n_treated", "n_control", "unsupported_treated",
    "unsupported_control", "unsupported_n",
]


def _example(x1, x2, d, *, score="ATE"):
    data, estimate = make_overlap_data_and_estimate(np.full(len(d), .5), d)
    frame = data.df.assign(x1=x1, x2=x2)
    data = CausalData.from_df(frame, treatment="d", outcome="y", confounders=["x1", "x2"])
    estimate = estimate.model_copy(update={"estimand": score, "confounders": ["x2", "x1"]})
    return data, estimate


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_scan_reports_only_gaps_for_the_estimand_and_coexists_with_explicit_group(score):
    d = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    data, estimate = _example([2, 4, 4, 5, 2, 2, 5, 5], [7, 7, 9, 9, 3, 3, 7, 7], d, score=score)
    scanned = run_overlap_diagnostics(data, estimate, check_confounders=True)
    explicit = run_overlap_diagnostics(
        data, estimate, check_confounders=True, support_group=pd.Series(d, index=data.df.index),
    )
    expected = [
        ["x2", 9, 2, 0, 2, 0, 2],
        ["x2", 3, 0, 2, 0, 2, 2],
        ["x1", 2, 0, 3, 0, 3, 3],
        ["x1", 4, 2, 0, 2, 0, 2],
    ]
    if score == "ATTE":
        expected = [row for row in expected if row[2] > 0]
    table = scanned["problem_groups"]
    assert list(table.columns) == PROBLEM_COLUMNS
    assert table.to_numpy().tolist() == expected
    assert scanned["unsupported_n"] == 0
    assert "support_by_group" not in scanned
    assert explicit["unsupported_n"] == (len(d) if score == "ATE" else int(d.sum()))
    assert explicit["support_by_group"]["unsupported_n"].sum() == explicit["unsupported_n"]
    pd.testing.assert_frame_equal(explicit["problem_groups"], table)


@pytest.mark.parametrize("bins", [None, np.int64(3)])
def test_scan_matches_manual_groups_after_drop_and_finite_filtering(bins):
    # In the retained sample, x1 has exactly ten distinct levels. Multiple
    # requested quantile cuts of x2 fall in its mass of 32 identical zeros.
    n_good = 50
    x1 = np.r_[np.arange(n_good) % 10, np.arange(30, 52)]
    x2 = np.r_[np.zeros(32), np.arange(1, 19), np.arange(100, 122)]
    d = np.arange(len(x1)) % 2
    raw = np.where(d, .8, .2)
    fitted = np.full(d.size, .5)
    raw[n_good] = np.nan
    fitted[n_good + 1] = np.inf
    order = np.random.default_rng(42).permutation(d.size)
    retained = order < n_good
    keep = order < n_good + 2
    data, estimate = _example(x1[order], x2[order], d[order])
    data.df.index = pd.Index(1000 + order, name="original_id")
    diag = estimate.diagnostic_data.model_copy(update={
        "overlap_policy": "drop", "overlap_mask": keep, "d": d[order][keep],
        "m_hat_raw": raw[order][keep], "m_hat": fitted[order][keep],
    })
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    options = {} if bins is None else {"confounder_bins": bins}
    scanned = run_overlap_diagnostics(
        data, estimate, check_confounders=True, return_summary=False, **options,
    )
    assert "summary" not in scanned

    # The other interior nearest-rank cut is the 40th observation (8) for
    # five bins, or the 34th (2) for three bins. Do not split the zero tie.
    cut = 8 if bins is None else 2
    observed = data.df.loc[retained, "x2"]
    limits = [(0, 0), (1, cut), (cut + 1, 18)]
    labels = [pd.Interval(low, high, closed="both") for low, high in limits]
    levels = pd.cut(observed, bins=[-1, 0, cut, 18], labels=labels)
    groups = {"x2": levels.reindex(data.df.index), "x1": data.df["x1"]}
    manual = []
    for name in estimate.confounders:
        report = run_overlap_diagnostics(data, estimate, support_group=groups[name])
        table = report["support_by_group"].query("unsupported_n > 0").copy()
        table.insert(0, "confounder", name)
        manual.append(table)
    expected = pd.concat(manual, ignore_index=True)
    actual = scanned["problem_groups"]
    # Interval labels and exact numeric levels intentionally share one column.
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_dtype=False)
    mixed = (actual["n_treated"] > 0) & (actual["n_control"] > 0)
    assert mixed.any()


def test_heavy_ties_and_uint64_quantiles_preserve_observed_limits():
    n = 200
    x1 = np.r_[np.zeros(182, dtype=int), np.arange(1, 19)]
    base = 2**63 + 71
    x2 = np.uint64(base) + np.arange(n, dtype=np.uint64)
    d = (x1 > 0).astype(int)
    data, estimate = _example(x1, x2, d)
    diag = estimate.diagnostic_data.model_copy(update={"m_hat_raw": np.where(d, .8, .2)})
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    table = run_overlap_diagnostics(data, estimate, check_confounders=True)["problem_groups"]

    zero_inflated = table.loc[table["confounder"] == "x1"]
    assert zero_inflated["group"].tolist() == [
        pd.Interval(0, 0, closed="both"), pd.Interval(1, 18, closed="both"),
    ]
    assert zero_inflated["unsupported_n"].tolist() == [182, 18]
    distinct = table.loc[table["confounder"] == "x2"]
    limits = [(int(group.left), int(group.right)) for group in distinct["group"]]
    assert limits == [(base + i, base + i + 39) for i in range(0, n, 40)]
    assert distinct["unsupported_n"].tolist() == [40] * 5


def test_tied_maximum_preserves_a_small_lower_tail():
    x = np.r_[np.arange(1, 19), np.full(182, 19)]
    d = (x < 19).astype(int)
    data, estimate = _example(x, np.arange(len(d)) % 2, d, score="ATTE")
    table = run_overlap_diagnostics(data, estimate, check_confounders=True)["problem_groups"]
    flagged = table.loc[table["confounder"] == "x1"]
    assert flagged["group"].tolist() == [pd.Interval(1, 18, closed="both")]
    assert flagged["unsupported_n"].tolist() == [18]


def test_float16_confounder_keeps_exact_interval_limits():
    x1 = np.arange(20, dtype=np.float16) + np.float16(1.25)
    d = np.repeat([0, 1], 10)
    data, estimate = _example(x1, 50 + np.arange(20) % 4, d)
    table = run_overlap_diagnostics(data, estimate, check_confounders=True)["problem_groups"]
    intervals = table.loc[table["confounder"] == "x1", "group"]
    assert intervals.tolist() == [
        pd.Interval(i + 1.25, i + 4.25, closed="both") for i in [0, 4, 12, 16]
    ]


def test_scan_is_optional_and_empty_result_has_stable_columns():
    d = np.tile([0, 1], 12)
    data, estimate = _example(np.repeat(np.arange(12), 2), np.repeat([3, 4, 5], 8), d)
    baseline = run_overlap_diagnostics(data, estimate)
    scanned = run_overlap_diagnostics(data, estimate, check_confounders=True)
    assert "problem_groups" not in baseline
    assert scanned["problem_groups"].empty
    assert list(scanned["problem_groups"].columns) == PROBLEM_COLUMNS
    pd.testing.assert_frame_equal(scanned["summary"], baseline["summary"])


def test_scan_uses_the_global_caliper_for_each_confounder():
    d = np.tile([0, 0, 1, 1], 2)
    data, estimate = _example([2] * 4 + [3] * 4, [8, 8, 8, 8, 7, 9, 7, 9], d)
    logits = np.array([0, .01, .10, .11, -4, 4, -4, 4])
    diag = estimate.diagnostic_data.model_copy(update={"m_hat_raw": 1 / (1 + np.exp(-logits))})
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    scanned = run_overlap_diagnostics(data, estimate, check_confounders=True)
    # The first four rows have opposite-arm gaps of .09-.11. The pooled
    # caliper covers those distances; a separate per-group one would not.
    assert scanned["support_caliper"] > .11
    assert scanned["problem_groups"].empty


@pytest.mark.parametrize("bins", [True, 1, 0, 2.5])
def test_scan_rejects_invalid_bin_count(bins):
    data, estimate = make_overlap_data_and_estimate(np.full(20, .5), np.arange(20) % 2)
    with pytest.raises((TypeError, ValueError), match="confounder_bins"):
        run_overlap_diagnostics(data, estimate, check_confounders=True, confounder_bins=bins)


def _one_hot_example(arms, raw, *, score="ATE", **confounders):
    n, k = raw.shape
    names = [f"d{j}" for j in range(k)]
    d = np.eye(k, dtype=int)[arms]
    frame = pd.DataFrame(d, columns=names).assign(y=np.linspace(0, 1, n), **confounders)
    data = CausalData.from_df(
        frame, treatment_names=names, control_treatment=names[0], outcome="y",
        confounders=list(confounders),
    )
    estimate = _make_manual_estimate(data=data, d=d, m_hat=np.full((n, k), 1 / k), m_hat_raw=raw)
    diag = estimate.diagnostic_data.model_copy(update={"score": score})
    return data, estimate.model_copy(update={
        "diagnostic_data": diag, "estimand": score, "confounders": list(confounders),
    })


@pytest.mark.parametrize("score, expected_flag", [("ATE", "RED"), ("ATTE", "YELLOW")])
def test_two_arm_support_matches_binary_and_grades_the_fitted_target(score, expected_flag):
    arms = np.repeat([0, 1], [6, 12])
    # One unmatched raw propensity in each arm. The fitted probabilities are all 0.5.
    p = np.full(arms.size, .5)
    p[[5, 17]] = [.1, .9]
    binary_data, binary_estimate = make_overlap_data_and_estimate(p, arms)
    binary = run_overlap_diagnostics(
        binary_data, binary_estimate.model_copy(update={"estimand": score}), check_confounders=True,
    )
    data, estimate = _one_hot_example(
        arms, np.column_stack([1 - p, p]), score=score, x1=binary_data.df.x1, x2=binary_data.df.x2,
    )
    scanned = run_overlap_diagnostics(data, estimate, check_confounders=True)
    row = scanned["overlap"]["by_comparison"].iloc[0]
    assert row["support_rate_baseline"] == pytest.approx(binary["support_rate_control"])
    for metric in ("support_rate_treated", "support_rate", "support_caliper", "unsupported_n"):
        assert row[metric] == pytest.approx(binary[metric])
    assert row["flag_support_rate"] == row["overall_flag"] == expected_flag
    assert not row["pass"]
    assert scanned["overall_flag"] == expected_flag
    summary = scanned["summary"].set_index(["comparison", "metric"])
    assert summary.loc[("d0 vs d1", "support_rate")].tolist() == [row["support_rate"], expected_flag]
    assert summary.loc[("d0 vs d1", "unsupported_n")].tolist() == [row["unsupported_n"], "NA"]
    problems = scanned["problem_groups"]
    assert problems["comparison"].unique().tolist() == ["d0 vs d1"]
    pd.testing.assert_frame_equal(problems.drop(columns="comparison"), binary["problem_groups"])

    relaxed = run_multi_overlap(
        data, estimate, thresholds={"support_rate_warn": .8, "support_rate_strong": .75},
    )
    assert relaxed["overall_flag"] == "GREEN"
    assert relaxed["overlap"]["pass"]
    assert "problem_groups" not in relaxed


def test_one_hot_scan_uses_pair_specific_conditional_probabilities_and_confounder_bins():
    arms = np.tile([0, 1, 2], 6)
    # d1's conditional propensity is exactly 1/4 in both arms, even where
    # both marginal probabilities are below the numerical floor used for KS.
    tiny = 2.0 ** -50
    raw = np.array([[.375, .125, .5], [3 * tiny, tiny, 1 - 4 * tiny], [.1, .1, .8]])[arms]
    # d0 vs d1 has twelve distinct levels, d0 vs d2 has seven.
    x = np.column_stack([np.arange(6), np.arange(6, 12), np.full(6, 20)]).ravel()
    data, estimate = _one_hot_example(arms, raw, x=x)
    report = run_multi_overlap(
        data, estimate, check_confounders=True, confounder_bins=2, return_summary=False,
    )
    assert "summary" not in report
    pairs = report["overlap"]["by_comparison"].set_index("comparison")
    assert pairs.loc["d0 vs d1", "support_rate"] == 1
    assert pairs.loc["d0 vs d1", "ks"] == 1
    assert pairs.loc["d0 vs d2", "support_rate"] == 0
    table = report["problem_groups"]
    assert list(table.columns) == ["comparison", *PROBLEM_COLUMNS]
    assert table["confounder"].unique().tolist() == ["x"]
    first = table[table["comparison"] == "d0 vs d1"]
    assert first["group"].tolist() == [
        pd.Interval(0, 5, closed="both"), pd.Interval(6, 11, closed="both"),
    ]
    assert first[["unsupported_treated", "unsupported_control", "unsupported_n"]].to_numpy().tolist() == [
        [0, 6, 6], [6, 0, 6],
    ]
    second = table[table["comparison"] == "d0 vs d2"].set_index("group")
    assert second["unsupported_n"].to_dict() == {**dict.fromkeys(range(6), 1), 20: 6}
    assert second.at[20, "n_treated"] == 6


@pytest.mark.parametrize("reason", ["singleton", "undefined_conditional"])
def test_unavailable_pair_support_preserves_other_comparisons_and_empty_group_columns(reason):
    arms = np.array([0, 1, 2, 0, 1, 0, 1, 2])
    if reason == "singleton":
        arms = arms[:-1]
    raw = np.full((len(arms), 3), 1 / 3)
    if reason == "undefined_conditional":
        raw[2] = [0., 1., 0.]
    x = np.array([7, 7, 9, 8, 8, 7, 7, 9])[:len(arms)]
    data, estimate = _one_hot_example(arms, raw, x=x)
    report = run_overlap_diagnostics(data, estimate, check_confounders=True)
    pairs = report["overlap"]["by_comparison"].set_index("comparison")
    assert pairs.at["d0 vs d1", "support_rate"] == 1
    for metric in (
        "support_rate", "support_rate_treated", "support_rate_baseline", "support_caliper", "unsupported_n",
    ):
        assert pd.isna(pairs.at["d0 vs d2", metric])
    assert pairs.at["d0 vs d2", "flag_support_rate"] == "NA"
    assert report["problem_groups"].empty
    assert list(report["problem_groups"].columns) == ["comparison", *PROBLEM_COLUMNS]


@pytest.mark.parametrize("runner", [run_multi_overlap, run_overlap_diagnostics], ids=["legacy", "shared"])
def test_one_hot_scan_checks_external_row_order_and_bin_count(runner):
    data = _make_multi_causal_data(n=36)
    estimate = _make_estimate(data)
    diag = estimate.diagnostic_data.model_copy(update={"x": None})
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    order = np.arange(len(data.df))
    i, j = order[data.df["d_0"] == 1][:2]
    order[[i, j]] = order[[j, i]]
    reordered = data.model_copy(update={"df": data.df.iloc[order].set_axis(data.df.index)})
    with pytest.raises(ValueError, match="fitted sample"):
        runner(reordered, estimate, check_confounders=True)
    with pytest.raises(ValueError, match="confounder_bins"):
        runner(data, estimate, check_confounders=True, confounder_bins=True)
