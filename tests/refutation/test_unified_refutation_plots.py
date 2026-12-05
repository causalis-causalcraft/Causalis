import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from causalis.data_contracts import CausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness.refutation import (
    plot_feature_importance, plot_influence_instability, plot_propensity_reliability,
)
from causalis.scenarios.unconfoundedness.refutation.overlap.overlap_validation import _calibration_report
from causalis.scenarios.unconfoundedness._multi_utils import _trim_multiclass_propensity


def fitted(k, *, diagnostics=True, n_jobs=1):
    rng = np.random.default_rng(22)
    labels = rng.permutation(np.arange(240) % k)
    names = [f"arm_{i}" for i in range(k)]
    x = rng.normal(size=(len(labels), 2))
    df = pd.DataFrame(x, columns=["age", "spend"])
    df["id"] = rng.permutation(len(labels)) + 1000
    df["outcome"] = 4 + x[:, 0] + (labels + 1) * (1 + x[:, 1]) + rng.normal(size=len(x))
    for arm, name in enumerate(names):
        df[name] = labels == arm
    data = CausalData.from_df(df, treatment_names=names[1:] + names[:1], control_treatment=names[0],
                              outcome="outcome", confounders=["age", "spend"], user_id="id")
    model = IRM(data, ml_g=LinearRegression(), ml_m=LogisticRegression(), normalize_ipw=True,
                n_folds=3, random_state=132, store_diagnostics=diagnostics, n_jobs=n_jobs).fit()
    return data, model


@pytest.mark.parametrize("k", [2, 3, 15])
def test_arm_panels_use_native_importance_and_raw_one_vs_rest_calibration(k):
    data, model = fitted(k)
    estimate = model.estimate()
    diag = estimate.diagnostic_data
    payload = diag.feature_importance
    assert set(payload["nuisances"]) == {"m", *(f"g{i}" for i in range(k))}
    assert payload["feature_names"] == data.confounders
    for nuisance in payload["nuisances"].values():
        assert nuisance["available"] and nuisance["n_folds"] == 3
        assert nuisance["std"].shape == (2,)
        assert nuisance["mean"].sum() == pytest.approx(1.0)
    fig = plot_feature_importance(estimate, dpi=35, top_k=1)
    assert len(fig.axes) == k + 1
    for j in range(k):
        assert data.treatment_names[j] in fig.axes[j + 1].get_title()
        assert len(fig.axes[j + 1].patches) == 1
        assert fig.axes[j + 1].patches[0].get_width() == pytest.approx(
            max(payload["nuisances"][f"g{j}"]["mean"])
        )

    fig = plot_propensity_reliability(estimate, data, n_bins=5, dpi=35, show_recalibration=False)
    assert len(fig.axes) == k
    for j, ax in enumerate(fig.axes):
        assert data.treatment_names[j] in ax.get_title()
        assert len(ax.lines) == 1
        table = _calibration_report(diag.m_hat_raw[:, j], diag.d[:, j], n_bins=5)["reliability_table"]
        table = table.loc[table["count"] > 0].sort_values("mean_p")
        np.testing.assert_allclose(ax.collections[0].get_offsets(), table[["mean_p", "frac_pos"]])

    fig = plot_influence_instability(estimate, top_k=2, dpi=35)
    assert len(fig.axes) == 2 * (k - 1)
    for arm, ax in enumerate(fig.axes[::2], start=1):
        assert data.treatment_names[arm] in ax.get_title()
        assert len(ax.patches) == 2


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_influence_by_contrast_matches_fitted_and_alternate_thresholds(score):
    data, model = fitted(3)
    estimate = model.estimate(score=score)
    diag = estimate.diagnostic_data
    top_k, k = 6, 2
    for options in ({}, {"use_estimator_psi": False}, {"overlap_threshold": 0.30}):
        fig = plot_influence_instability(estimate, data, top_k=top_k, treatment_idx=k,
                                         annotate=False, dpi=40, **options)
        assert len(fig.axes) == 2
        if "overlap_threshold" in options:
            m = _trim_multiclass_propensity(diag.m_hat_raw, 0.30)
            d, g, y = diag.d, diag.g_hat, diag.y.ravel()
            if score == "ATE":
                h = d / m
                h /= h.mean(axis=0)
                residual = y[:, None] - g
                correction = (h * residual).mean(axis=0)
                arm_signal = g + h * (residual - correction) + correction
                signal = arm_signal[:, k] - arm_signal[:, 0]
                expected = signal - signal.mean()
            else:
                w = d[:, k] / d[:, k].mean()
                w0 = (d[:, 0] / d[:, k].mean()) * (m[:, k] / m[:, 0])
                signal = (w - w0) * (y - g[:, 0])
                expected = signal - w * signal.mean()
        else:
            expected = model.psi_[:, k - 1]
        top = np.argsort(-np.abs(expected))[:top_k]
        np.testing.assert_allclose([b.get_width() for b in fig.axes[0].patches], np.abs(expected[top]))
        assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == data.user_id.iloc[top].astype(str).tolist()
        assert "arm_2 vs arm_0" in fig.axes[0].get_title()
        assert sum(len(c.get_offsets()) for c in fig.axes[1].collections) == top_k


def test_plot_selections_fallback_alignment_and_diagnostic_flags():
    data, model = fitted(3)
    estimate = model.estimate()
    fig, axis = plt.subplots()
    try:
        assert plot_propensity_reliability(estimate, ax=axis, treatment_idx=2) is fig
        with pytest.raises(ValueError, match="ax"):
            plot_propensity_reliability(estimate, ax=axis)
    finally:
        plt.close(fig)
    diag = estimate.diagnostic_data.model_copy(update={"d": None, "y": None, "psi": None})
    legacy = estimate.model_copy(update={"diagnostic_data": diag})
    assert len(plot_propensity_reliability(legacy, data, treatment_idx=[2, 0], dpi=30).axes) == 2
    assert len(plot_influence_instability(legacy, data, top_k=2, dpi=30).axes) == 4
    with pytest.raises(ValueError, match="cluster"):
        plot_influence_instability(estimate, influence_level="cluster")
    with pytest.raises(ValueError, match="treatment_idx"):
        plot_influence_instability(estimate, treatment_idx=0)
    data.df = data.df.iloc[::-1].copy()
    for plot in (plot_propensity_reliability, plot_influence_instability):
        with pytest.raises(ValueError, match="order|sample"):
            plot(legacy, data)
    _, light = fitted(2, diagnostics=False)
    assert light.feature_importance_ is None
    for plot in (plot_feature_importance, plot_propensity_reliability, plot_influence_instability):
        with pytest.raises(ValueError, match="diagnostic"):
            plot(light.estimate())


def test_detached_multi_estimate_roundtrips_all_three_plots():
    _, model = fitted(3)
    original = model.estimate()
    payload = original.model_dump()
    restored = MultiCausalEstimate.model_validate(payload)
    assert getattr(restored.diagnostic_data, "_model", None) is None
    np.testing.assert_array_equal(restored.diagnostic_data.psi, original.diagnostic_data.psi)
    assert restored.diagnostic_data.treatment_names == original.treatment
    for plot in (plot_feature_importance, plot_propensity_reliability, plot_influence_instability):
        assert plot(restored, dpi=35).axes

    payload["diagnostic_data"] = {}  # old base-class dump
    old = MultiCausalEstimate.model_validate(payload)
    with pytest.raises(ValueError, match="store_diagnostics=True"):
        plot_propensity_reliability(old)


def test_parallel_importances_match_independent_fold_refits_and_skip_without_diagnostics(monkeypatch):
    data, model = fitted(3, n_jobs=2)
    diag = model.estimate().diagnostic_data
    expected = []
    for fold in np.unique(diag.folds):
        train = (diag.folds != fold) & data.df["arm_2"].eq(1).to_numpy()
        learner = LinearRegression().fit(data.df.loc[train, data.confounders], data.outcome[train])
        absolute = np.abs(learner.coef_)
        expected.append(absolute / absolute.sum())
    actual = diag.feature_importance["nuisances"]["g2"]
    np.testing.assert_allclose(actual["mean"], np.mean(expected, axis=0))
    np.testing.assert_allclose(actual["std"], np.std(expected, axis=0, ddof=1))

    def unexpected_importance(*args, **kwargs):
        pytest.fail("A lightweight fit accessed native importances.")

    monkeypatch.setattr("causalis.scenarios.unconfoundedness._multi_irm._extract_native_feature_importance",
                        unexpected_importance)
    model.fit(store_diagnostics=False)
    assert model.feature_importance_ is None
