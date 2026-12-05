import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from causalis.data_contracts.causal_diagnostic_data import UnconfoundednessDiagnosticData
from causalis.data_contracts.causal_estimate import CausalEstimate
from causalis.dgp.causaldata import CausalData
from causalis.scenarios.unconfoundedness.refutation.overlap.overlap_validation import run_overlap_diagnostics
from causalis.scenarios.unconfoundedness.refutation.score.score_validation import run_score_diagnostics
from causalis.scenarios.unconfoundedness.refutation.unconfoundedness.unconfoundedness_validation import (
    run_unconfoundedness_diagnostics,
)


def _build_estimate(
    data: CausalData, diag: UnconfoundednessDiagnosticData, *, value: float = 0.0
) -> CausalEstimate:
    d = np.asarray(diag.d, dtype=int).ravel()
    y = np.asarray(diag.y, dtype=float).ravel()
    y_t = y[d == 1]
    y_c = y[d == 0]
    return CausalEstimate(
        estimand=diag.score or "ATE",
        model="IRM",
        model_options={"normalize_ipw": bool(getattr(diag, "normalize_ipw", False))},
        value=value,
        ci_upper_absolute=value + 0.1,
        ci_lower_absolute=value - 0.1,
        alpha=0.05,
        p_value=1.0,
        is_significant=False,
        n_treated=int(np.sum(d)),
        n_control=int(np.sum(1 - d)),
        treatment_mean=float(np.mean(y_t)) if y_t.size else 0.0,
        control_mean=float(np.mean(y_c)) if y_c.size else 0.0,
        outcome="y",
        treatment="d",
        confounders=list(data.confounders),
        diagnostic_data=diag,
    )


def test_score_diagnostics_prefers_estimator_psi_when_available():
    n = 20
    d = np.array([0, 1] * (n // 2), dtype=int)
    m = np.full(n, 0.5, dtype=float)
    x1 = np.linspace(-1.0, 1.0, n)
    y = 0.2 + 0.8 * d + 0.1 * x1
    g0 = np.full(n, 0.2, dtype=float)
    g1 = np.full(n, 1.0, dtype=float)

    psi = np.linspace(-2.0, 2.0, n, dtype=float)
    expected_se = float(np.std(psi, ddof=1) / np.sqrt(n))

    df = pd.DataFrame({"y": y, "d": d, "x1": x1})
    data = CausalData(df=df, treatment="d", outcome="y", confounders=["x1"])
    diag = UnconfoundednessDiagnosticData(
        m_hat=m,
        d=d,
        y=y,
        x=df[["x1"]].to_numpy(dtype=float),
        g0_hat=g0,
        g1_hat=g1,
        psi=psi,
        score="ATE",
    )
    estimate = _build_estimate(data, diag)

    report = run_score_diagnostics(data, estimate)

    assert report["meta"]["used_estimator_psi"] is True
    assert np.isclose(float(report["influence_diagnostics"]["se_plugin"]), expected_se)


def _fold_estimate(score: str):
    d = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=int)
    y = np.linspace(0.1, 0.8, d.size)
    x1 = np.linspace(-1.0, 1.0, d.size)
    m = np.full(d.size, 0.5, dtype=float)
    g0 = np.full(d.size, 0.1, dtype=float)
    g1 = np.full(d.size, 0.9, dtype=float)
    theta = 0.75
    psi_a = -np.ones_like(d) if score == "ATE" else -d / d.mean()
    centered = np.array([1.0, 2.0, -1.0, -2.0, 3.0, 4.0, -3.0, -4.0])
    folds = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int)

    df = pd.DataFrame({"y": y, "d": d, "x1": x1})
    data = CausalData(df=df, treatment="d", outcome="y", confounders=["x1"])
    diag = UnconfoundednessDiagnosticData(
        m_hat=m,
        d=d,
        y=y,
        x=df[["x1"]].to_numpy(dtype=float),
        g0_hat=g0,
        g1_hat=g1,
        psi_b=centered - psi_a * theta,
        folds=folds,
        score=score,
    )
    return data, _build_estimate(data, diag, value=theta)


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_max_shift_stays_positive_when_signed_fold_moments_cancel(score):
    data, estimate = _fold_estimate(score)

    report = run_score_diagnostics(data, estimate, return_summary=True)
    fold_table = report["fold_table"]
    assert list(fold_table.columns) == ["fold", "n", "theta_minus_k", "psi_mean", "psi_var"]
    np.testing.assert_allclose(fold_table["theta_minus_k"], [estimate.value - 2.5, estimate.value + 2.5])
    np.testing.assert_allclose(fold_table["psi_mean"], [5.0, -5.0])
    np.testing.assert_allclose(fold_table["psi_var"], 5.0 / 3 if score == "ATE" else 20.0 / 3)
    assert np.dot(fold_table["n"], fold_table["psi_mean"]) == pytest.approx(0.0)
    assert report["max_shift"] == pytest.approx(2.5)

    summary = report["summary"].set_index("metric")
    assert "oos_moment_test" not in report
    assert "oos_max_abs_t" not in summary.index
    assert summary.loc["max_shift", "value"] == pytest.approx(2.5)
    se = report["influence_diagnostics"]["se_plugin"]
    assert report["max_shift_standardized"] == pytest.approx(2.5 / se)
    assert summary.loc["max_shift", "flag"] == report["flags"]["max_shift"]


def test_max_shift_flag_boundary_and_overall_scope():
    data, estimate = _fold_estimate("ATE")
    diagnostic = estimate.diagnostic_data
    influence = np.array([-7., 1., 1., 1., 1., 1., 1., 1.])

    def run(shift, psi=influence):
        diag = diagnostic.model_copy(update={
            "psi": psi,
            "psi_b": np.where(diagnostic.folds == 0, shift, -shift),
        })
        return run_score_diagnostics(
            data, estimate.model_copy(update={"diagnostic_data": diag, "value": 0.0})
        )

    baseline = run(0.0)
    warn = baseline["thresholds"]["max_shift_warn"]
    strong = baseline["thresholds"]["max_shift_strong"]
    assert warn == pytest.approx(norm.ppf(1 - 0.10 / 4), rel=1e-14)
    assert strong == pytest.approx(norm.ppf(1 - 0.01 / 4), rel=1e-14)
    assert baseline["influence_diagnostics"]["se_plugin"] == 1.0
    assert baseline["overall_flag"] == "GREEN"
    for shift, expected in (
        (np.nextafter(warn, -np.inf), "GREEN"),
        (warn, "YELLOW"),
        (np.nextafter(strong, -np.inf), "YELLOW"),
        (strong, "RED"),
    ):
        report = run(shift)
        assert report["max_shift_standardized"] == shift
        assert report["flags"]["max_shift"] == expected
        assert report["overall_flag"] == baseline["overall_flag"]

    zero_se = run(strong, psi=np.zeros_like(influence))
    assert zero_se["max_shift"] == strong
    assert np.isnan(zero_se["max_shift_standardized"])
    assert zero_se["flags"]["max_shift"] == "NA"


def test_max_shift_standardizes_each_unequal_fold_before_taking_max():
    data, estimate = _fold_estimate("ATE")
    folds = np.repeat([0, 1, 2], [1, 3, 4])
    signal = np.repeat([2., -.9, .175], [1, 3, 4])
    diagnostic = estimate.diagnostic_data.model_copy(update={
        "folds": folds, "psi_b": signal, "psi": signal,
    })
    estimate = estimate.model_copy(update={"diagnostic_data": diagnostic, "value": 0.0})

    report = run_score_diagnostics(data, estimate)
    se = report["influence_diagnostics"]["se_plugin"]
    # Fold 1 has the largest absolute shift, and fold 0 has the largest scaled shift.
    assert report["max_shift"] == pytest.approx(2.7 / 5)
    assert report["max_shift_standardized"] == pytest.approx(2. / np.sqrt(7.) / se)


@pytest.mark.parametrize(
    "update",
    [{"folds": None}, {"psi_b": None}, {"folds": np.zeros(8, dtype=int)}],
    ids=["no-fold-ids", "no-scores", "single-fold"],
)
def test_max_shift_is_nan_when_no_fold_comparison_is_available(update):
    data, estimate = _fold_estimate("ATE")
    diagnostic = estimate.diagnostic_data.model_copy(update=update)
    estimate = estimate.model_copy(update={"diagnostic_data": diagnostic})

    report = run_score_diagnostics(data, estimate)

    assert report["fold_table"].empty
    assert np.isnan(report["max_shift"])
    assert np.isnan(report["max_shift_standardized"])
    assert report["flags"]["max_shift"] == "NA"
    assert np.isnan(report["summary"].set_index("metric").loc["max_shift", "value"])


def test_atte_max_shift_skips_fold_with_no_treated_observations_in_its_complement():
    data, estimate = _fold_estimate("ATTE")
    d = estimate.diagnostic_data.d
    psi_b = np.where(d == 1, 2.0 * (estimate.value + 1.0), -2.0)
    diagnostic = estimate.diagnostic_data.model_copy(update={"folds": 1 - d, "psi_b": psi_b})
    estimate = estimate.model_copy(update={"diagnostic_data": diagnostic})

    report = run_score_diagnostics(data, estimate, return_summary=False)

    fold_table = report["fold_table"].set_index("fold")
    assert np.isnan(fold_table.loc[0, "theta_minus_k"])
    assert fold_table.loc[1, "theta_minus_k"] == pytest.approx(estimate.value + 1.0)
    assert report["max_shift"] == pytest.approx(1.0)
    assert np.isnan(report["max_shift_standardized"])
    assert report["flags"]["max_shift"] == "NA"


def test_atte_fold_roots_use_fitted_treated_share_after_diagnostic_filtering():
    data, estimate = _fold_estimate("ATTE")
    x = estimate.diagnostic_data.x.copy()
    x[1, 0] = np.nan  # Drop one control from fold 0 without changing the fitted scores.
    diagnostic = estimate.diagnostic_data.model_copy(update={"x": x})
    estimate = estimate.model_copy(update={"diagnostic_data": diagnostic})

    report = run_score_diagnostics(data, estimate)

    fold_table = report["fold_table"].set_index("fold")
    assert fold_table["n"].tolist() == [3, 4]
    np.testing.assert_allclose(fold_table["theta_minus_k"], [estimate.value - 2.5, estimate.value + 2.0])
    assert report["max_shift"] == pytest.approx(2.5)
    se = report["influence_diagnostics"]["se_plugin"]
    assert report["max_shift_standardized"] == pytest.approx(2.5 / (se * np.sqrt(3 / 4)))


def test_unconfoundedness_uses_w_bar_for_weighted_ate_balance():
    d = np.array([1, 1, 0, 0], dtype=int)
    m = np.full(4, 0.5, dtype=float)
    x1 = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)
    y = 0.5 + d

    df = pd.DataFrame({"y": y, "d": d, "x1": x1})
    data = CausalData(df=df, treatment="d", outcome="y", confounders=["x1"])

    diag_unweighted = UnconfoundednessDiagnosticData(
        m_hat=m,
        d=d,
        y=y,
        x=df[["x1"]].to_numpy(dtype=float),
        g0_hat=np.zeros(4),
        g1_hat=np.ones(4),
        score="ATE",
    )
    est_unweighted = _build_estimate(data, diag_unweighted)
    out_unweighted = run_unconfoundedness_diagnostics(data, est_unweighted)

    diag_weighted = diag_unweighted.model_copy(update={"w_bar": np.array([10.0, 1.0, 1.0, 1.0])})
    est_weighted = _build_estimate(data, diag_weighted)
    out_weighted = run_unconfoundedness_diagnostics(data, est_weighted)

    smd_unweighted = float(out_unweighted["balance"]["smd"]["x1"])
    smd_weighted = float(out_weighted["balance"]["smd"]["x1"])

    assert np.isclose(smd_unweighted, 0.0)
    assert smd_weighted > 0.0


def test_overlap_prefers_raw_propensity_when_available():
    d = np.array([0, 1, 0, 1, 0, 1], dtype=int)
    y = np.array([0.1, 0.9, 0.2, 1.0, 0.1, 1.1], dtype=float)
    x1 = np.arange(d.size, dtype=float)

    m_raw = np.array([0.001, 0.999, 0.10, 0.90, 0.20, 0.80], dtype=float)
    m_clipped = np.clip(m_raw, 0.1, 0.9)

    df = pd.DataFrame({"y": y, "d": d, "x1": x1})
    data = CausalData(df=df, treatment="d", outcome="y", confounders=["x1"])
    diag = UnconfoundednessDiagnosticData(
        m_hat=m_clipped,
        m_hat_raw=m_raw,
        d=d,
        y=y,
        overlap_threshold=0.1,
    )
    estimate = _build_estimate(data, diag)

    report = run_overlap_diagnostics(data, estimate)

    assert report["meta"]["propensity_source"] == "m_hat_raw"
    assert report["edge_mass"]["share_below_001"] > 0.0


def test_recomputing_legacy_weighted_influence_honors_saved_variance_convention():
    data, estimate = _fold_estimate("ATE")
    diag = estimate.diagnostic_data
    w = np.linspace(0.5, 1.5, len(diag.d))
    diag = diag.model_copy(update={"w": w, "w_bar": w[::-1], "normalize_ipw": True})
    estimate = estimate.model_copy(update={
        "diagnostic_data": diag,
        "model_options": {"se_approx_weight_norm": True, "se_approx_hajek": True},
    })
    h1 = diag.d / diag.m_hat
    h0 = (1 - diag.d) / (1 - diag.m_hat)
    psi = (w * (diag.g1_hat - diag.g0_hat) - estimate.value
           + w[::-1] * ((diag.y - diag.g1_hat) * h1 / h1.mean()
                        - (diag.y - diag.g0_hat) * h0 / h0.mean()))
    report = run_score_diagnostics(data, estimate)
    assert report["influence_diagnostics"]["se_plugin"] == pytest.approx(psi.std(ddof=1) / np.sqrt(w.size))
