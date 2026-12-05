"""Public and legacy entry points for binary and one-hot IRM diagnostics."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.scenarios.unconfoundedness import IRM, refutation
from causalis.scenarios.unconfoundedness._multi_utils import _trim_multiclass_propensity


def _fit(k):
    rng = np.random.default_rng(42)
    labels = rng.permutation(np.tile(np.arange(k), 12))
    names = ["control"] + [f"arm_{i}" for i in range(1, k)]
    frame = pd.DataFrame(np.eye(k, dtype=np.int8)[labels], columns=names)
    frame["feature"] = rng.normal(size=len(frame))
    frame["outcome"] = 10 + labels / k + frame.feature + rng.normal(size=len(frame))
    options = dict(df=frame, treatment_names=names, outcome="outcome", confounders=["feature"],
                   control_treatment=names[0])
    data, legacy = CausalData(**options), MultiCausalData(**options)
    model = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="prior"),
                n_folds=3, normalize_ipw=False, store_diagnostics=True, random_state=9).fit()
    return data, legacy, model


@pytest.fixture(scope="module", params=[2, 3, 15], ids=lambda k: f"{k}-arm")
def fitted(request):
    return _fit(request.param)


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_public_reports_match_legacy_and_align_to_fitted_contrasts(fitted, score):
    data, legacy, model = fitted
    estimate = model.estimate(score=score)
    names = data.treatment_names
    for folder, mod, name in (
        ("score", "score_validation", "run_score_diagnostics"),
        ("overlap", "overlap_validation", "run_overlap_diagnostics"),
        ("unconfoundedness", "unconfoundedness_validation", "run_unconfoundedness_diagnostics"),
    ):
        public = getattr(refutation, name)
        leaf = import_module(f"causalis.scenarios.unconfoundedness.refutation.{folder}.{mod}")
        old = import_module(f"causalis.scenarios.multi_unconfoundedness.refutation.{folder}.{mod}")
        new_private = import_module(f"causalis.scenarios.unconfoundedness.refutation.{folder}._multi_{mod}")
        assert public is getattr(leaf, name)
        assert old is new_private
        report = public(data, estimate)
        expected = getattr(old, name)(legacy, estimate)
        pd.testing.assert_frame_equal(report["summary"], expected["summary"])
        assert report["params"]["score"] == score
        if folder == "score":
            assert report["meta"]["comparisons"] == estimate.contrast_labels
            assert report["meta"]["used_estimator_psi"]
            np.testing.assert_allclose(
                report["influence_diagnostics"]["by_comparison"]["se_plugin"],
                estimate.diagnostic_data.psi.std(axis=0, ddof=1) / np.sqrt(len(data.df)),
            )
        elif folder == "overlap":
            assert list(report["calibration"]["by_arm"]) == names
            for j, arm in enumerate(names):
                cal = report["calibration"]["by_arm"][arm]
                assert cal["n"] == len(data.df)
                raw = estimate.diagnostic_data.m_hat_raw[:, j]
                expected_brier = np.mean((raw - data.df[arm].to_numpy()) ** 2)
                assert cal["brier"] == pytest.approx(expected_brier)
        else:
            assert list(report["balance"]["smd"].columns) == [f"control vs {name}" for name in names[1:]]
            balance = refutation.validate_unconfoundedness_balance(data, estimate)
            pd.testing.assert_frame_equal(balance["smd"], report["balance"]["smd"])


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_scores_use_post_once_and_override_uses_raw_once(fitted, score):
    data, _, model = fitted
    estimate = model.estimate(score=score)
    diag = estimate.diagnostic_data
    n, k = diag.d.shape
    rng = np.random.default_rng(17)
    raw = rng.dirichlet(np.full(k, .3), size=n)
    stored = _trim_multiclass_propensity(raw, .5 / k)
    diag = diag.model_copy(update=dict(m_hat=stored, m_hat_raw=raw, trimming_threshold=.5 / k,
                                       psi_b=None, psi=None))
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    for threshold in (None, .1 / k):
        kwargs = {} if threshold is None else {"overlap_threshold": threshold}
        # A threshold override invalidates any score from the original fit.
        tested = estimate
        if threshold is not None:
            stale = np.zeros_like(diag.g_hat[:, 1:])
            tested = estimate.model_copy(update={"diagnostic_data": diag.model_copy(update={"psi": stale, "psi_b": stale})})
        result = refutation.run_score_diagnostics(None, tested, **kwargs)
        m = stored if threshold is None else _trim_multiclass_propensity(raw, threshold)
        residual = diag.y.reshape(-1, 1) - diag.g_hat
        if score == "ATE":
            correction = diag.d / m * residual
            signal = diag.g_hat[:, 1:] - diag.g_hat[:, [0]] + correction[:, 1:] - correction[:, [0]]
            target = estimate.value if threshold is None else signal.mean(axis=0)
            expected = signal - target
        else:
            active = diag.d[:, 1:]
            contrast_weight = active - diag.d[:, [0]] * m[:, 1:] / m[:, [0]]
            signal = contrast_weight * residual[:, [0]] / active.mean(axis=0)
            target = estimate.value if threshold is None else signal.mean(axis=0)
            expected = signal - active * target / active.mean(axis=0)
        table = result["influence_diagnostics"]["by_comparison"]
        np.testing.assert_allclose(table["se_plugin"], expected.std(axis=0, ddof=1) / np.sqrt(n))
    with pytest.raises(ValueError, match="only one"):
        refutation.run_score_diagnostics(data, estimate, trimming_threshold=.01, overlap_threshold=.02)
    diag = diag.model_copy(update={"m_hat_raw": None})
    with pytest.raises(ValueError, match="m_hat_raw"):
        refutation.run_score_diagnostics(data, estimate.model_copy(update={"diagnostic_data": diag}),
                                        trimming_threshold=.01)


def test_one_hot_fallback_validates_row_order_and_roles(fitted):
    data, _, model = fitted
    estimate = model.estimate()
    diag = estimate.diagnostic_data.model_copy(update={"x": None, "d": None, "y": None,
                                                       "residual_plot_cache": None})
    estimate = estimate.model_copy(update={"diagnostic_data": diag})
    reordered = data.model_copy(update={"df": data.df.iloc[::-1].reset_index(drop=True)})
    for runner in (refutation.run_score_diagnostics, refutation.run_overlap_diagnostics,
                   refutation.run_unconfoundedness_diagnostics,
                   lambda d, e: refutation.plot_residual_diagnostics(e, data=d, dpi=35)):
        with pytest.raises(ValueError, match="fitted sample"):
            runner(reordered, estimate)
    refutation.run_score_diagnostics(data, estimate)
    with pytest.raises(ValueError, match="Pass data"):
        refutation.run_score_diagnostics(None, estimate)
    with pytest.raises(ValueError, match="[Tt]reatment"):
        refutation.run_overlap_diagnostics(data, estimate.model_copy(update={"treatment": list(reversed(estimate.treatment))}))
    with pytest.raises(ValueError, match="observation"):
        refutation.run_score_diagnostics(data, estimate, influence_level="cluster")


def test_plots_use_selected_fitted_arm_and_respect_scatter_cap():
    data, _, model = _fit(3)
    estimate = model.estimate()
    diag = estimate.diagnostic_data
    mapping = {"d": diag.d, "m_hat": diag.m_hat, "m_hat_raw": diag.m_hat_raw,
               "treatment_names": data.treatment_names}
    for obj in (diag, estimate, mapping, {"diagnostic_data": mapping}):
        fig = refutation.plot_m_overlap(obj, treatment_idx=2, kde=False, dpi=40)
        assert len(fig.axes) == 1
        assert "arm_2" in fig.axes[0].get_title()
    cal = refutation.run_overlap_diagnostics(data, estimate, n_bins=4)["calibration"]["by_arm"]
    assert all(arm["n_bins"] == 4 for arm in cal.values())
    fig = refutation.overlap_plot(data, estimate, treatment_idx=1, kde=False)
    assert len(fig.axes) == 1
    fig = refutation.plot_residual_diagnostics(estimate, max_scatter_points=3, dpi=40)
    for ax in fig.axes[:-1]:
        assert len(ax.collections[0].get_offsets()) == 3
    assert len(refutation.love_plot(data, estimate, dpi=40).axes) == 2


def test_binary_convenience_wrappers():
    data, _, _ = _fit(2)
    binary = CausalData(df=data.df, treatment="arm_1", outcome="outcome", confounders=["feature"])
    estimate = IRM(binary, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="prior"),
                   n_folds=3, random_state=9, store_diagnostics=True).fit().estimate()
    assert len(refutation.overlap_plot(binary, estimate, kde=False).axes) == 1
    balance = refutation.validate_unconfoundedness_balance(binary, estimate)
    pd.testing.assert_series_equal(balance["smd"], refutation.run_unconfoundedness_diagnostics(binary, estimate)["balance"]["smd"])
