"""Public IRM regression examples for calibration and normalized ATE weights."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression

from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness.refutation import plot_propensity_reliability, run_overlap_diagnostics


def fit_example(arms, *, one_hot, ml_m, normalize=False):
    df = pd.DataFrame({
        "x": np.arange(len(arms)) % 13,
        "y": 2 + np.sin(np.arange(len(arms))),
        "t": (arms == 1).astype(int),
    })
    roles = {"treatment": "t"}
    if one_hot:
        names = ["c", "t", "u"][:len(np.unique(arms))]
        for k, name in enumerate(names):
            df[name] = (arms == k).astype(int)
        roles = {"treatment_names": names, "control_treatment": "c"}
    data = CausalData.from_df(df, outcome="y", confounders=["x"], **roles)
    model = IRM(
        data, ml_m=ml_m, ml_g=DummyRegressor(), n_folds=4,
        random_state=42, normalize_ipw=normalize,
    ).fit()
    return data, model, model.estimate()


@pytest.mark.parametrize("one_hot", [False, True])
def test_constant_calibrated_propensity_has_unidentified_slope(one_hot):
    # Every training fold has exactly the true treatment rate 0.2.
    arms = np.tile([1, 0, 0, 0, 0], 100)
    data, _, estimate = fit_example(arms, one_hot=one_hot, ml_m=DummyClassifier(strategy="prior"))
    calibration = run_overlap_diagnostics(data, estimate)["calibration"]
    if one_hot:
        calibration = calibration["by_arm"]["t"]
    assert calibration["ece"] == pytest.approx(0.0, abs=1e-12)
    assert calibration["flags"]["slope"] == calibration["flags"]["intercept"] == "NA"
    assert np.isnan(calibration["recalibration"]["slope"])
    assert np.isnan(calibration["recalibration"]["intercept"])

    fig = plot_propensity_reliability(estimate, data, dpi=50)
    try:
        for ax in fig.axes:
            assert [line.get_label() for line in ax.lines] == ["Perfect calibration"]
            points = ax.collections[0].get_offsets()
            np.testing.assert_allclose(points[:, 0], points[:, 1], atol=1e-12)
            assert "Slope (beta) = N/A" in ax.texts[0].get_text()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("one_hot", [False, True])
def test_user_threshold_changes_calibration_flags(one_hot):
    arms = np.tile([1, 0, 0, 0, 0], 100)
    data, _, estimate = fit_example(arms, one_hot=one_hot, ml_m=DummyClassifier(strategy="uniform"))
    report = run_overlap_diagnostics(data, estimate, thresholds={
        "ece_warn": .90, "ece_strong": .91, "intercept_warn": 1.5, "intercept_strong": 2.0,
    })
    calibration = report["calibration"]["by_arm"]["t"] if one_hot else report["calibration"]
    assert calibration["ece"] == pytest.approx(.30)
    assert calibration["flags"]["ece"] == "GREEN"
    # logit(p)=0 in every row, so alpha=logit(mean(D)) even though beta is undefined.
    assert calibration["recalibration"]["intercept"] == pytest.approx(np.log(.2 / .8))
    assert calibration["flags"]["intercept"] == "GREEN"


def test_one_hot_hajek_overlap_tails_use_full_population_denominator():
    arms = np.tile([0, 1, 2], 100)
    data, model, estimate = fit_example(
        arms, one_hot=True, ml_m=DummyClassifier(strategy="uniform"), normalize=True,
    )
    by_arm = run_overlap_diagnostics(data, estimate)["overlap"]["by_comparison"]
    # Hájek ATE residual weights have mean 1 over the entire fitted sample.
    d = data.df[data.treatment_names].to_numpy(dtype=float)
    raw = d / model.m_hat_
    fitted_weight = raw / raw.mean(axis=0)
    expected = [np.median(fitted_weight[d[:, k] == 1, k]) for k in (1, 2)]
    np.testing.assert_allclose(by_arm["tails_treated_median"], expected)
    np.testing.assert_allclose(by_arm["tails_baseline_median"], np.median(fitted_weight[d[:, 0] == 1, 0]))


@pytest.mark.parametrize("one_hot", [False, True])
def test_nonconstant_calibration_slope_obeys_explicit_bounds(one_hot):
    x = np.arange(1000) % 13
    arms = (np.random.default_rng(42).random(len(x)) < 0.15 + 0.05 * x).astype(int)
    data, _, estimate = fit_example(arms, one_hot=one_hot, ml_m=LogisticRegression())
    report = run_overlap_diagnostics(data, estimate, thresholds={
        "slope_strong_lo": 2.0, "slope_warn_lo": 3.0, "slope_warn_hi": 4.0, "slope_strong_hi": 5.0,
    })
    calibration = report["calibration"]["by_arm"]["t"] if one_hot else report["calibration"]
    assert 0.8 < calibration["recalibration"]["slope"] < 1.2
    assert calibration["flags"]["slope"] == "RED"
