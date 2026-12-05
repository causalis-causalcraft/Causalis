"""One-hot sensitivity, matched-fold benchmarks, and pointwise protocol decisions."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.scenarios.unconfoundedness import IRM, MultiTreatmentIRM
from causalis.scenarios.unconfoundedness.refutation import (
    compute_bias_aware_ci, get_sensitivity_summary, interpret_sensitivity_analysis,
    run_sensitivity_protocol, sensitivity_analysis, sensitivity_benchmark, sensitivity_benchmark_group,
)
from causalis.scenarios.multi_unconfoundedness.refutation import sensitivity_analysis as legacy_sensitivity
from causalis.shared import rank_confounder_clusters


def _data(k=3, *, binary=False):
    rng = np.random.default_rng(42)
    n = 300
    arm = rng.permutation(n) % k if k == 2 else rng.choice(k, size=n, p=[.45, .35, .20])
    x = rng.normal(size=(n, 3))
    outcome = 10 + 3 * (arm == 1) - 0.1 * (arm == 2) + x @ [.4, .6, .7] + rng.normal(size=n)
    frame = pd.DataFrame(x, columns=["x1", "x2", "x3"])
    frame["y"] = outcome
    names = ["control", "a", "b"][:k]
    for i, name in enumerate(names):
        frame[name] = (arm == i).astype("int8")
    roles = {"treatment": "a"} if binary else {"treatment_names": names, "control_treatment": "control"}
    return CausalData(df=frame, outcome="y", confounders=["x1", "x2", "x3"], **roles)


def _fit(data, *, seed=14, store=True):
    return IRM(data, ml_g=LinearRegression(), ml_m=DummyClassifier(strategy="prior"), n_folds=3,
               random_state=seed, normalize_ipw=False, store_diagnostics=store).fit()


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_two_arms_reduce_to_binary_sensitivity(score):
    scalar = _fit(_data(2, binary=True)).estimate(score=score)
    one_hot = _fit(_data(2)).estimate(score=score)
    for name in ("sigma2", "nu2", "riesz_rep", "m_alpha", "psi_sigma2", "psi_nu2", "psi"):
        np.testing.assert_allclose(np.ravel(getattr(one_hot.diagnostic_data, name)),
                                   np.ravel(getattr(scalar.diagnostic_data, name)), atol=1e-12)
    kwargs = dict(cf_y=.2, cf_d=.1, rho=.7)
    binary_result, multi_result = [sensitivity_analysis(est, **kwargs) for est in (scalar, one_hot)]
    for name in ("theta", "theta_bounds_cofounding", "bias_aware_ci", "rv", "rva"):
        np.testing.assert_allclose(multi_result[name], binary_result[name], atol=1e-12)
    assert multi_result["contrast_labels"] == "a vs control"


def test_atte_pointwise_math_reporting_and_requested_sampling_level():
    data = _data()
    irm = IRM(data, ml_g=LinearRegression(), ml_m=LogisticRegression(), n_folds=3,
              random_state=14, normalize_ipw=False).fit()
    estimate = irm.estimate(score="ATTE", alpha=.1)
    diag = estimate.diagnostic_data
    d, e = diag.d, diag.m_hat
    y = data.outcome.to_numpy()
    residual_squared = np.square(y - (d * diag.g_hat).sum(axis=1))
    sigma2 = residual_squared.mean()
    expected_ci = []
    for j in (1, 2):
        share = d[:, j].mean()
        expected_rr = (d[:, j] - d[:, 0] * e[:, j] / e[:, 0]) / share
        expected_m_alpha = d[:, j] * (1 + e[:, j] / e[:, 0]) / share**2
        np.testing.assert_allclose(diag.riesz_rep[:, j-1], expected_rr)
        np.testing.assert_allclose(diag.m_alpha[:, j-1], expected_m_alpha)
        nu_score = 2 * expected_m_alpha - expected_rr**2
        nu2 = nu_score.mean()
        np.testing.assert_allclose(diag.nu2[j-1], nu2)
        numerator = expected_rr * (y - diag.g_hat[:, 0])
        weights = d[:, j] / share
        theta_j = numerator.sum() / weights.sum()
        effect_if = (numerator - weights * theta_j) / weights.mean()
        base = np.sqrt(sigma2 * nu2)
        nu_if = nu_score - nu2 - 2 * nu2 * (weights - 1)
        bias_if = (nu2 * (residual_squared - sigma2) + sigma2 * nu_if) / (2 * base)
        cf_d_j = [.1, .2][j-1]
        strength = np.sqrt(.1 * cf_d_j / (1 - cf_d_j))
        endpoints = [
            theta_j + sign * strength * base + sign * norm.ppf(.90)
            * np.std(effect_if + sign * strength * bias_if, ddof=1) / np.sqrt(len(y))
            for sign in (-1, 1)
        ]
        expected_ci.append(endpoints)

    interpreted = interpret_sensitivity_analysis(estimate, cf_y=.1, cf_d=[.1,.2], alpha=.2)
    assert list(interpreted["by_comparison"]) == ["a vs control", "b vs control"]
    assert [entry["raw"]["params"]["cf_d"] for entry in interpreted["by_comparison"].values()] == [.1, .2]
    np.testing.assert_allclose(interpreted["raw"]["bias_aware_ci"], expected_ci)
    assert get_sensitivity_summary(estimate)
    theta, se = irm.coef_, irm.se_
    ci = np.column_stack([theta - norm.ppf(.90)*se, theta + norm.ppf(.90)*se])
    np.testing.assert_allclose(interpreted["raw"]["sampling_ci"], ci)
    without_se = estimate.model_copy(update={"model_options": {}})
    np.testing.assert_allclose(compute_bias_aware_ci(without_se, alpha=.2)["sampling_ci"], ci)
    legacy_dict = {"coefficient": theta, "alpha": .1, "diagnostic_data": diag,
                   "confidence_interval": np.column_stack([estimate.ci_lower_absolute, estimate.ci_upper_absolute])}
    np.testing.assert_allclose(compute_bias_aware_ci(legacy_dict, alpha=.2)["sampling_ci"], ci)
    legacy_diag = diag.model_copy(update=dict(sigma2=None, nu2=None, psi=None, psi_sigma2=None, psi_nu2=None))
    legacy = estimate.model_copy(update={"diagnostic_data": legacy_diag})
    recovered = compute_bias_aware_ci(legacy, cf_y=.1, cf_d=[.1, .2], alpha=.2)
    np.testing.assert_allclose(recovered["bias_aware_ci"], expected_ci)
    for fn in (sensitivity_analysis, legacy_sensitivity, compute_bias_aware_ci):
        with pytest.raises(ValueError, match="use_signed_rr"):
            fn(estimate, use_signed_rr=True)


@pytest.mark.parametrize("binary,k", [(True, 2), (False, 2), (False, 3)])
def test_atte_riesz_influence_for_constant_assignment_probabilities(binary, k):
    # Under random assignment nu² = 1/p_active + 1/p_control. At equal
    # binary assignment its first derivative vanishes for every observation.
    arm = np.tile(np.arange(k), 30)
    frame = pd.DataFrame({"x": np.arange(len(arm)), "y": np.cos(arm + np.arange(len(arm)))})
    names = ["c", "a", "b"][:k]
    for i, name in enumerate(names):
        frame[name] = (arm == i).astype(int)
    roles = {"treatment": "a"} if binary else {"treatment_names": names, "control_treatment": "c"}
    model = _fit(CausalData.from_df(frame, outcome="y", confounders=["x"], **roles))
    diag = model.estimate("ATTE").diagnostic_data
    p = 1.0 / k
    expected = np.column_stack([
        -((arm == j) - p) / p**2 - ((arm == 0) - p) / p**2 for j in range(1, k)
    ])
    np.testing.assert_allclose(diag.nu2, 2 / p)
    np.testing.assert_allclose(np.reshape(diag.psi_nu2, expected.shape), expected, atol=1e-12)


def test_hajek_sensitivity_recovered_from_saved_nuisances_matches_fitted_result():
    data = _data()
    model = IRM(data, ml_g=LinearRegression(), ml_m=LogisticRegression(),
                n_folds=3, random_state=14, normalize_ipw=True).fit()
    result = model.estimate("ATE")
    saved = result.diagnostic_data.model_copy(
        update=dict(sigma2=None, nu2=None, psi=None, psi_sigma2=None, psi_nu2=None)
    )
    recovered = compute_bias_aware_ci(
        result.model_copy(update={"diagnostic_data": saved}), cf_y=.1, cf_d=.1
    )
    direct = compute_bias_aware_ci(result, cf_y=.1, cf_d=.1)
    np.testing.assert_allclose(recovered["bias_aware_ci"], direct["bias_aware_ci"])


def test_one_short_model_per_omission_reuses_unseeded_folds(monkeypatch):
    data = _data()
    model = _fit(data, seed=None, store=False)
    model.estimate(score="ATTE", diagnostic_data=False)
    long_folds = model._one_hot_model._full_sample_folds_.copy()
    calls = []
    original = MultiTreatmentIRM.fit

    def track(short, *args, **kwargs):
        result = original(short, *args, **kwargs)
        calls.append(tuple(short.data.confounders))
        np.testing.assert_array_equal(short._full_sample_folds_, long_folds)
        return result

    monkeypatch.setattr(MultiTreatmentIRM, "fit", track)
    individual = sensitivity_benchmark(model, data, ["x1", "x2"])
    joint = sensitivity_benchmark(model, ["x1", "x2"])
    explicit_joint = sensitivity_benchmark_group(model, data, ["x1", "x2"])
    assert calls == [("x2", "x3"), ("x1", "x3"), ("x3",), ("x3",)]
    assert individual.index.names == ["benchmark_confounder", "contrast"]
    pd.testing.assert_frame_equal(joint, explicit_joint)
    with pytest.raises(ValueError, match="score|estimand"):
        sensitivity_benchmark(model, ["x1"], {"score": "ATE"})
    data.df.iloc[0, data.df.columns.get_loc("x1")] += 1
    with pytest.raises(ValueError, match="fitted sample"):
        sensitivity_benchmark(model, ["x1"])
    assert len(calls) == 4


def test_protocol_resolves_directions_separately_and_requires_every_contrast(monkeypatch):
    data = _data()
    model = _fit(data)
    estimate = model.estimate(score="ATTE")
    calls = []
    original = MultiTreatmentIRM.fit

    def track(short, *args, **kwargs):
        calls.append(tuple(short.data.confounders))
        return original(short, *args, **kwargs)

    monkeypatch.setattr(MultiTreatmentIRM, "fit", track)
    report = run_sensitivity_protocol(estimate, data, benchmark_groups={"activity":["x1"], "again":["x1"]},
                                      decision_threshold=float(estimate.value[1])+.001)
    assert calls == [("x2", "x3")]
    first, second = report["by_comparison"].values()
    assert first["passed"] and first["direction"] == "positive"
    assert not second["passed"] and second["direction"] == "negative"
    assert report["status"] == "FAIL" and not report["passed"]
    assert report["inference"] == "pointwise"
    assert len(report["primary"]) == 4 and len(report["scenarios"]) == 12
    assert f"a vs control — {first['summary']}" in report["summary"]
    assert f"b vs control — {second['summary']}" in report["summary"]
    assert any("n_rep=1" in warning for warning in report["warnings"])
    assert report["boundary_benchmarks"] == report["benchmarks"].loc[
        report["benchmarks"]["boundary_calibration"], "benchmark"
    ].drop_duplicates().tolist()


@pytest.mark.parametrize("mode", ["binary", "one-hot", "legacy"])
@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_ranked_clusters_feed_the_same_sensitivity_protocol(mode, score):
    binary = mode == "binary"
    source = _data(2 if binary else 3, binary=binary)
    noise = np.random.default_rng(16).normal(scale=0.1, size=len(source.df))
    frame = source.df.assign(x4=source.df["x1"] + noise)
    data_type = MultiCausalData if mode == "legacy" else CausalData
    roles = {"treatment": "a"} if binary else {
        "treatment_names": source.treatment_names,
        "control_treatment": source.control_treatment,
    }
    data = data_type(df=frame, outcome="y", confounders=["x1", "x2", "x3", "x4"], **roles)
    estimate = IRM(
        data, ml_g=LinearRegression(), ml_m=LogisticRegression(),
        n_folds=3, random_state=14, store_diagnostics=True,
    ).fit().estimate(score=score)

    ranking = rank_confounder_clusters(
        data, estimate, min_abs_correlation=0.5, correlation_method="pearson",
        linkage_method="complete", max_samples=200_000, random_state=42,
    )
    assert ("importance_g2" in ranking.columns) == (not binary)
    benchmark_groups = {
        f"rank_{rank}_cluster_{row['cluster_id']}": list(row["features"])
        for rank, (_, row) in enumerate(ranking.head(3).iterrows(), start=1)
    }
    assert {tuple(group) for group in benchmark_groups.values()} == {
        ("x1", "x4"), ("x2",), ("x3",),
    }

    report = run_sensitivity_protocol(
        estimate, data, benchmark_groups=benchmark_groups, decision_threshold=0.0,
        direction="auto", preconditions_passed=True,
    )
    assert report["status"] == ("PASS" if report["passed"] else "FAIL")
    assert report["summary"] and isinstance(report["warnings"], list)
    if binary:
        comparisons = [report]
    else:
        assert report["inference"] == "pointwise"
        assert list(report["by_comparison"]) == ["a vs control", "b vs control"]
        comparisons = list(report["by_comparison"].values())
        assert report["passed"] == all(comparison["passed"] for comparison in comparisons)
    for role in ("primary", "stress", "adversarial"):
        assert len(report[role]) == len(benchmark_groups) * len(comparisons)
        for comparison in comparisons:
            assert list(comparison[role]["benchmark"]) == list(benchmark_groups)
            assert comparison[role]["scenario_valid"].all()


def _fit_sensitivity_snapshot(*, binary=False):
    data = _data(2 if binary else 3, binary=binary)
    return IRM(data, ml_g=LinearRegression(), ml_m=LogisticRegression(),
               n_folds=3, random_state=10, normalize_ipw=False, store_diagnostics=True).fit()


def test_nonzero_confounding_requires_moments():
    legacy = {"coefficient": [1., 2.], "std_error": [.1, .1]}
    with pytest.raises(ValueError):
        compute_bias_aware_ci(legacy, cf_y=.9, cf_d=.9)
    no_bias = compute_bias_aware_ci(legacy, cf_y=0., cf_d=.9)
    np.testing.assert_allclose(no_bias["bias_aware_ci"], no_bias["sampling_ci"])


@pytest.mark.parametrize("rho", [np.inf, np.nan, -1.01, 1.01])
def test_one_hot_sensitivity_rejects_invalid_correlations(rho):
    estimate = _fit_sensitivity_snapshot().estimate()
    with pytest.raises(ValueError, match="rho"):
        compute_bias_aware_ci(estimate, cf_y=.1, cf_d=.1, rho=[.5, rho])


@pytest.mark.parametrize("binary", [False, True])
def test_snapshot_and_model_cannot_mix_scores(binary):
    model = _fit_sensitivity_snapshot(binary=binary)
    snapshot = model.estimate(score="ATE")
    model.estimate(score="ATTE")
    result = compute_bias_aware_ci({"estimate": snapshot, "model": model}, cf_y=0., cf_d=0.)
    np.testing.assert_allclose(result["bias_aware_ci"], result["sampling_ci"])
    np.testing.assert_allclose(result["theta"], snapshot.value)


@pytest.mark.parametrize("binary", [False, True])
def test_snapshot_can_use_matching_model_when_diagnostics_are_omitted(binary):
    model = _fit_sensitivity_snapshot(binary=binary)
    snapshot = model.estimate(score="ATE", diagnostic_data=False)
    scenario = {"cf_y": .2, "cf_d": .1}
    expected = compute_bias_aware_ci(model, **scenario)
    supplied = {"estimate": snapshot, "model": model}
    np.testing.assert_allclose(compute_bias_aware_ci(supplied, **scenario)["bias_aware_ci"], expected["bias_aware_ci"])
    model.estimate(score="ATTE")
    with pytest.raises(ValueError, match="state"):
        compute_bias_aware_ci(supplied, **scenario)


def test_missing_influence_arrays_recover_same_ci_from_saved_nuisances():
    model = _fit_sensitivity_snapshot()
    estimate = model.estimate(score="ATE")
    diag = estimate.diagnostic_data
    legacy_diag = diag.model_copy(update={"psi": None, "psi_nu2": None, "psi_sigma2": None})
    legacy = estimate.model_copy(update={"diagnostic_data": legacy_diag})
    scenario = {"cf_y": .633, "cf_d": .633}
    expected = compute_bias_aware_ci(estimate, **scenario)["bias_aware_ci"]
    recovered = compute_bias_aware_ci(legacy, **scenario)["bias_aware_ci"]
    assert expected[0, 0] < 0 < expected[0, 1]
    np.testing.assert_allclose(recovered, expected)


def test_binary_summary_of_model_matches_its_completed_analysis():
    model = _fit_sensitivity_snapshot(binary=True)
    model.estimate(score="ATE")
    model.sensitivity_analysis(cf_y=.4, cf_d=.2)
    assert get_sensitivity_summary(model) == model.sensitivity_summary


@pytest.mark.parametrize("binary", [False, True])
def test_reestimating_atte_invalidates_cached_ate_summary(binary):
    model = _fit_sensitivity_snapshot(binary=binary)
    model.estimate(score="ATE")
    model.sensitivity_analysis(cf_y=.4, cf_d=.2)
    ate_summary = get_sensitivity_summary(model)
    atte = model.estimate(score="ATTE", alpha=.1)
    assert get_sensitivity_summary(model) != ate_summary
    assert get_sensitivity_summary(model) == get_sensitivity_summary(atte)
