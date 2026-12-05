import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression

from causalis.data_contracts import CausalData
from causalis.scenarios.multi_unconfoundedness.model import MultiTreatmentIRM
from causalis.scenarios.multi_unconfoundedness.refutation.score.score_validation import run_score_diagnostics


def _make_multi_causal_data(n: int = 180, seed: int = 42) -> CausalData:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)

    labels = np.tile(np.array([0, 1, 2], dtype=int), int(np.ceil(n / 3)))[:n]
    rng.shuffle(labels)
    d = np.eye(3, dtype=int)[labels]

    effects = np.array([0.0, -0.5, 0.8], dtype=float)
    y = 1.0 + 0.8 * x1 - 0.4 * x2 + effects[labels] + rng.normal(0.0, 0.1, size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "d_0": d[:, 0],
            "d_1": d[:, 1],
            "d_2": d[:, 2],
        }
    )

    return CausalData(
        df=df,
        outcome="y",
        treatment_names=["d_0", "d_1", "d_2"],
        confounders=["x1", "x2"],
        control_treatment="d_0",
    )


def _make_estimate(
    data: CausalData,
    *,
    normalize_ipw: bool = False,
    score: str = "ATE",
):
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        normalize_ipw=normalize_ipw,
        n_folds=3,
        random_state=1,
    ).fit()
    return model.estimate(score=score, diagnostic_data=True)


def test_multi_score_diagnostics_runs_and_returns_long_summary():
    data = _make_multi_causal_data(seed=17)
    estimate = _make_estimate(data)

    report = run_score_diagnostics(data, estimate, return_summary=True)

    assert "summary" in report
    summary = report["summary"]
    assert list(summary.columns) == ["comparison", "metric", "value", "flag"]
    assert {"d_1 vs d_0", "d_2 vs d_0"}.issubset(set(summary["comparison"]))
    assert {"se_plugin", "max_|t|", "oos_tstat_fold", "oos_tstat_strict"}.issubset(
        set(summary["metric"])
    )


def test_multi_score_diagnostics_exposes_core_blocks():
    data = _make_multi_causal_data(seed=33)
    estimate = _make_estimate(data)

    report = run_score_diagnostics(data, estimate, return_summary=True)

    assert "orthogonality_derivatives" in report
    assert "influence_diagnostics" in report
    assert "oos_moment_test" in report
    assert "flags" in report
    assert "flags_by_comparison" in report
    assert report["params"]["score"] == "ATE"


def test_multi_score_refutation_namespace_exposes_runner():
    import causalis.scenarios.multi_unconfoundedness.refutation as ref

    assert hasattr(ref, "run_score_diagnostics")


def test_multi_score_diagnostics_linearize_hajek_normalizers():
    data = _make_multi_causal_data(seed=71)
    estimate = _make_estimate(data, normalize_ipw=True)

    diag = estimate.diagnostic_data
    y = diag.y.reshape(-1)
    report = run_score_diagnostics(data, estimate, return_summary=True)

    assert report["params"]["normalize_ipw"] is True
    assert report["params"]["orthogonality_normalize_ipw"] is True
    assert report["meta"]["orthogonality_derivatives_use_score_normalization"] is True
    direction = np.ones(len(data.df))
    for k, label in enumerate(estimate.contrast_labels, start=1):
        subset = report["orthogonality_derivatives"].query("comparison == @label and basis == 0")
        for arm, sign, name in [(0, -1, "m0"), (k, 1, "mk")]:
            def correction(step):
                weight = diag.d[:, arm] / (diag.m_hat[:, arm] + step * direction)
                return sign * np.average(y - diag.g_hat[:, arm], weights=weight)

            step = 1e-6
            derivative = (correction(step) - correction(-step)) / (2 * step)
            assert subset.iloc[0][f"d_{name}"] == pytest.approx(derivative, abs=1e-8)
        assert subset.iloc[0]["d_gk"] == pytest.approx(0.0, abs=1e-12)
        assert subset.iloc[0]["d_g0"] == pytest.approx(0.0, abs=1e-12)

    # Older saved scores treated the Hájek denominator as fixed.
    options = dict(estimate.model_options)
    options.pop("se_approx_hajek", None)
    weights = diag.d / diag.m_hat
    weights /= weights.mean(axis=0)
    correction = weights * (y[:, None] - diag.g_hat)
    arm_if = diag.g_hat - diag.g_hat.mean(axis=0) + correction - weights * correction.mean(axis=0)
    legacy_signal = diag.g_hat + correction
    legacy_signal = legacy_signal[:, 1:] - legacy_signal[:, :1]
    legacy = estimate.model_copy(update={
        "model_options": options,
        "diagnostic_data": diag.model_copy(update={"psi_b": legacy_signal, "psi": legacy_signal - estimate.value}),
    })
    recovered = run_score_diagnostics(data, legacy)
    assert not recovered["meta"]["used_estimator_psi"]
    expected_se = (arm_if[:, 1:] - arm_if[:, :1]).std(axis=0, ddof=1) / np.sqrt(len(data.df))
    np.testing.assert_allclose(recovered["influence_diagnostics"]["by_comparison"]["se_plugin"], expected_se)


def test_multi_score_diagnostics_support_atte_estimates():
    data = _make_multi_causal_data(seed=91)
    estimate = _make_estimate(data, score="ATTE")

    report = run_score_diagnostics(data, estimate, return_summary=True)

    assert report["params"]["score"] == "ATTE"
    assert report["params"]["normalize_ipw"] is False
    assert report["params"]["orthogonality_normalize_ipw"] is False
    assert list(report["summary"].columns) == ["comparison", "metric", "value", "flag"]
    assert {"d_1 vs d_0", "d_2 vs d_0"}.issubset(set(report["summary"]["comparison"]))
    assert np.allclose(report["orthogonality_derivatives"]["d_gk"].to_numpy(dtype=float), 0.0)
    assert np.allclose(report["orthogonality_derivatives"]["t_gk"].to_numpy(dtype=float), 0.0)

    diagnostic = estimate.diagnostic_data
    active = diagnostic.d[:, 1:]
    treated_weights = active / active.mean(axis=0)
    score = diagnostic.psi_b - treated_weights * estimate.value
    expected_se = score.std(axis=0, ddof=1) / np.sqrt(len(data.df))
    comparison = report["influence_diagnostics"]["by_comparison"]
    np.testing.assert_allclose(comparison["se_plugin"], expected_se)
    np.testing.assert_allclose(estimate.model_options["std_error"], expected_se)

    fold_table = report["oos_moment_test"]["fold_table"]
    for row in fold_table.itertuples(index=False):
        arm = estimate.contrast_labels.index(row.comparison)
        test = diagnostic.folds == row.fold
        theta_train = diagnostic.psi_b[~test, arm].sum() / treated_weights[~test, arm].sum()
        heldout_score = diagnostic.psi_b[test, arm] - treated_weights[test, arm] * theta_train
        assert row.theta_minus_k == pytest.approx(theta_train)
        assert row.psi_mean == pytest.approx(heldout_score.mean())


def test_max_shift_flags_agree_across_multi_comparison_reports():
    data = _make_multi_causal_data(n=18)
    estimate = _make_estimate(data)
    diag = estimate.diagnostic_data
    folds = np.repeat(np.arange(3), 6)
    signal = np.repeat([1.0, 101.0, 1001.0], 6)
    signals = np.column_stack([np.tile([0.0, 2.0], 9), signal])
    theta = signals.mean(axis=0)
    diag = diag.model_copy(update={"folds": folds, "psi": signals - theta, "psi_b": signals})
    estimate = estimate.model_copy(update={"diagnostic_data": diag, "value": theta})
    report = run_score_diagnostics(data, estimate)
    stability = report["fold_stability"]
    assert stability["available"]
    by_comparison = stability["by_comparison"].set_index("comparison").loc[estimate.contrast_labels]
    np.testing.assert_allclose(by_comparison["max_shift"], [0.0, 950 / 3])
    se = (signals - theta).std(axis=0, ddof=1) / np.sqrt(len(folds))
    np.testing.assert_allclose(
        by_comparison["max_shift_standardized"], by_comparison["max_shift"] * np.sqrt(2) / se,
    )
    table = stability["fold_table"]
    table = table[table["comparison"] == estimate.contrast_labels[1]]
    np.testing.assert_allclose(table["psi_mean"], [-550, -400, 950])
    expected = ["GREEN", "RED"]
    summary = report["summary"].query("metric == 'max_shift'").set_index("comparison")
    flags = report["flags_by_comparison"].set_index("comparison")
    assert summary.loc[estimate.contrast_labels, "flag"].tolist() == expected
    assert flags.loc[estimate.contrast_labels, "max_shift"].tolist() == expected
    assert report["flags"]["max_shift"] == "RED"
    assert not report["oos_moment_test"]["available"]
    assert stability["by_comparison"][["p_value_fold", "p_value_strict"]].isna().all().all()
    assert report["flags"]["oos_moment"] == "NA"


def test_multi_max_shift_grade_requires_all_atte_fold_estimates_per_arm():
    data = _make_multi_causal_data()
    estimate = _make_estimate(data, score="ATTE")
    diag = estimate.diagnostic_data
    folds = np.where(diag.d[:, 1], 0, 1 + np.arange(len(data.df)) % 2)
    diag = diag.model_copy(update={"folds": folds})
    report = run_score_diagnostics(data, estimate.model_copy(update={"diagnostic_data": diag}))

    unavailable, available = estimate.contrast_labels
    by_comparison = report["fold_stability"]["by_comparison"].set_index("comparison")
    assert np.isfinite(by_comparison.loc[unavailable, "max_shift"])
    assert np.isnan(by_comparison.loc[unavailable, "max_shift_standardized"])
    assert np.isfinite(by_comparison.loc[available, "max_shift_standardized"])
    flags = report["flags_by_comparison"].set_index("comparison")["max_shift"]
    assert flags.loc[unavailable] == "NA"
    assert flags.loc[available] in {"GREEN", "YELLOW", "RED"}
    assert report["flags"]["max_shift"] == flags.loc[available]
