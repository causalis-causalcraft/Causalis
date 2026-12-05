import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression

import causalis.scenarios.multi_unconfoundedness.model as multi_irm_module
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts import CausalData
from causalis.scenarios.multi_unconfoundedness.model import MultiTreatmentIRM
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness._multi_utils import _trim_multiclass_propensity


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
            "d0": d[:, 0],
            "d1": d[:, 1],
            "d2": d[:, 2],
        }
    )

    return CausalData(
        df=df,
        outcome="y",
        treatment_names=["d0", "d1", "d2"],
        confounders=["x1", "x2"],
        control_treatment="d0",
    )


def _make_selection_multi_causal_data(n: int = 900, seed: int = 123) -> CausalData:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)

    logits = np.column_stack(
        [
            np.zeros(n, dtype=float),
            1.3 * x1 - 0.2 * x2,
            -1.0 * x1 + 0.4 * x2,
        ]
    )
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)

    labels = np.array([rng.choice(3, p=p_i) for p_i in probs], dtype=int)
    d = np.eye(3, dtype=int)[labels]

    y0 = 2.0 + 0.7 * x1 - 0.5 * x2 + rng.normal(0.0, 0.25, size=n)
    tau1 = 1.0 + 1.1 * x1
    tau2 = -0.4 + 0.8 * x1
    y = y0 + (labels == 1) * tau1 + (labels == 2) * tau2

    df = pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "d0": d[:, 0],
            "d1": d[:, 1],
            "d2": d[:, 2],
        }
    )
    return CausalData(
        df=df,
        outcome="y",
        treatment_names=["d0", "d1", "d2"],
        confounders=["x1", "x2"],
        control_treatment="d0",
    )


def test_multi_treatment_irm_returns_multicausal_estimate():
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=1,
    )

    result = model.fit().estimate(alpha=0.05)

    assert isinstance(result, MultiCausalEstimate)
    assert result.value.shape == (2,)
    assert result.p_value.shape == (2,)
    assert result.n_control == int(np.sum(data.df["d0"].to_numpy() == 1))
    assert result.n_treated == int(np.sum(data.df[["d1", "d2"]].to_numpy() == 1))
    assert result.contrast_labels == ["d1 vs d0", "d2 vs d0"]
    assert np.array_equal(
        result.n_treated_by_arm,
        np.array(
            [
                int(np.sum(data.df["d1"].to_numpy() == 1)),
                int(np.sum(data.df["d2"].to_numpy() == 1)),
            ]
        ),
    )
    assert result.diagnostic_data is not None
    assert result.diagnostic_data.m_hat_raw is not None
    assert result.diagnostic_data.m_hat_raw.shape == result.diagnostic_data.m_hat.shape


@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_multi_treatment_irm_summary_uses_causalestimate_style_with_one_column_per_contrast(score):
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=1,
    )
    result = model.fit().estimate(score=score, alpha=0.05)
    summary = result.summary()

    assert summary.index.name == "field"
    assert summary.columns.tolist() == ["d1 vs d0", "d2 vs d0"]
    assert summary.index.tolist() == [
        "outcome",
        "estimand",
        "model",
        "value",
        "value_relative",
        "alpha",
        "p_value",
        "is_significant",
        "is_significant_bonferroni",
        "n_treated",
        "n_control",
        "treatment_mean",
        "control_mean",
        "time",
    ]
    assert summary.loc["outcome"].tolist() == [data.outcome_name, data.outcome_name]
    assert "ci_abs:" in summary.loc["value", "d1 vs d0"]
    assert "ci_abs:" in summary.loc["value", "d2 vs d0"]
    assert summary.loc["n_treated", "d1 vs d0"] == int(np.sum(data.df["d1"].to_numpy() == 1))
    assert summary.loc["n_treated", "d2 vs d0"] == int(np.sum(data.df["d2"].to_numpy() == 1))
    assert summary.loc["n_control", "d1 vs d0"] == int(np.sum(data.df["d0"].to_numpy() == 1))
    assert summary.loc["n_control", "d2 vs d0"] == int(np.sum(data.df["d0"].to_numpy() == 1))
    df = data.df
    raw_control_mean = df.loc[df["d0"] == 1, "y"].mean()
    for arm, contrast in zip(["d1", "d2"], result.contrast_labels):
        raw_treatment_mean = df.loc[df[arm] == 1, "y"].mean()
        assert summary.loc["treatment_mean", contrast] == f"{raw_treatment_mean:.4f}"
        assert summary.loc["control_mean", contrast] == f"{raw_control_mean:.4f}"
    pd.testing.assert_frame_equal(model.summary_, summary)


def test_multi_treatment_irm_requires_one_hot_data():
    model = MultiTreatmentIRM(
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=2,
    )
    with pytest.raises(TypeError, match="one-hot CausalData"):
        model.fit(data="invalid")


def test_multi_treatment_irm_enforces_probabilistic_classifier_for_ml_m():
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=DummyRegressor(strategy="mean"),
        n_folds=2,
    )
    with pytest.raises(ValueError, match="ml_m must be a classifier"):
        model.fit()


def test_multi_treatment_irm_validates_alpha():
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=1,
    ).fit()

    with pytest.raises(ValueError, match="alpha must be in"):
        model.estimate(alpha=1.0)


def test_multi_treatment_irm_rejects_too_many_folds():
    data = _make_multi_causal_data(n=9, seed=7)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=4,
        random_state=1,
    )
    with pytest.raises(ValueError, match="minimum treatment class count"):
        model.fit()


def test_multi_treatment_irm_handles_single_class_binary_outcome_arm_fold():
    n = 90
    x1 = np.linspace(-1.0, 1.0, n)
    x2 = np.linspace(1.0, -1.0, n)
    labels = np.tile(np.array([0, 1, 2], dtype=int), n // 3)
    d = np.eye(3, dtype=int)[labels]

    # Binary outcome with one treatment arm always zero -> per-arm folds can be single-class.
    y = np.zeros(n, dtype=int)
    y[labels == 2] = 1
    # Break exact equality with treatment columns while keeping arm-level degeneracy.
    y[0] = 1

    df = pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "d0": d[:, 0],
            "d1": d[:, 1],
            "d2": d[:, 2],
        }
    )
    data = CausalData(
        df=df,
        outcome="y",
        treatment_names=["d0", "d1", "d2"],
        confounders=["x1", "x2"],
        control_treatment="d0",
    )

    model = MultiTreatmentIRM(
        data=data,
        ml_g=LogisticRegression(max_iter=1000),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=0,
    )
    result = model.fit().estimate()
    assert isinstance(result, MultiCausalEstimate)
    assert np.all(np.isfinite(model.g_hat_))


def test_multi_treatment_irm_trimmed_propensity_rows_sum_to_one():
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=1,
    ).fit()

    row_sums = model.m_hat_.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-10, rtol=0.0)
    assert np.all(model.m_hat_ >= model.trimming_threshold - 1e-12)


def test_multi_treatment_irm_atte_score_matches_closed_form_and_disables_hajek():
    model = MultiTreatmentIRM(normalize_ipw=True)
    model.score = "ATTE"

    y = np.array([1.2, 2.1, 0.9, 1.7], dtype=float)
    d = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 1, 0],
        ],
        dtype=int,
    )
    g_hat = np.array(
        [
            [1.0, 1.5, 0.8],
            [1.1, 2.0, 1.4],
            [0.7, 1.2, 1.0],
            [1.3, 1.8, 1.1],
        ],
        dtype=float,
    )
    m_hat = np.array(
        [
            [0.55, 0.25, 0.20],
            [0.30, 0.45, 0.25],
            [0.25, 0.20, 0.55],
            [0.28, 0.52, 0.20],
        ],
        dtype=float,
    )

    y_col, _, h, psi_a, psi_b = model._compute_score_terms(
        y=y,
        d=d,
        g_hat=g_hat,
        m_hat=m_hat,
        score="ATTE",
    )

    g0_hat = g_hat[:, [0]]
    residual0 = y_col - g0_hat
    d0 = d[:, [0]].astype(float)
    dk = d[:, 1:].astype(float)
    pk = dk.mean(axis=0)
    ratio = m_hat[:, 1:] / m_hat[:, [0]]
    expected_psi_b = (dk / pk[None, :]) * residual0 - (d0 / pk[None, :]) * ratio * residual0

    np.testing.assert_allclose(psi_b, expected_psi_b, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(h, d / m_hat, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(psi_a, -dk / pk, atol=0.0, rtol=0.0)


def test_multi_treatment_irm_atte_api_uses_single_score():
    data = _make_selection_multi_causal_data(seed=202)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=23,
    ).fit()

    result = model.estimate(score="ATTE", diagnostic_data=False)

    assert result.estimand == "ATTE"
    assert np.all(np.isfinite(result.value))
    assert np.all(np.isfinite(result.value_relative))


def test_multi_treatment_irm_rejects_legacy_atte_variant_kwarg():
    data = _make_multi_causal_data(seed=88)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=5,
    ).fit()

    with pytest.raises(TypeError, match="atte_variant"):
        model.estimate(score="ATE", atte_variant="dr")


def test_multi_treatment_irm_atte_differs_from_ate_under_selection_on_x():
    data = _make_selection_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=7,
    ).fit()

    ate = model.estimate(score="ATE", diagnostic_data=False)
    atte = model.estimate(score="ATTE", diagnostic_data=False)

    assert ate.estimand == "ATE"
    assert atte.estimand == "ATTE"
    assert ate.value.shape == (2,)
    assert atte.value.shape == (2,)
    assert np.all(np.isfinite(ate.value))
    assert np.all(np.isfinite(atte.value))
    assert np.max(np.abs(ate.value - atte.value)) > 0.1


def test_multi_treatment_irm_ate_is_stable_after_atte_calls():
    data = _make_selection_multi_causal_data(seed=222)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=13,
    ).fit()

    ate_before = model.estimate(score="ATE", diagnostic_data=False)
    _ = model.estimate(score="ATTE", diagnostic_data=False)
    ate_after = model.estimate(score="ATE", diagnostic_data=False)

    np.testing.assert_allclose(ate_before.value, ate_after.value, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ate_before.ci_lower_absolute, ate_after.ci_lower_absolute, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ate_before.ci_upper_absolute, ate_after.ci_upper_absolute, rtol=1e-10, atol=1e-12)


def test_multi_treatment_irm_atte_intervals_match_closed_form():
    data = _make_selection_multi_causal_data(seed=321)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=11,
    ).fit()

    result = model.estimate(score="ATTE")

    df = data.df
    treatment = df[data.treatment_names].to_numpy(dtype=float)
    treated_share = treatment[:, 1:].mean(axis=0)
    treated_weight = treatment[:, 1:] / treated_share
    control_weight = (
        treatment[:, [0]] * model.m_hat_[:, 1:] / model.m_hat_[:, [0]] / treated_share
    )
    g0 = model.g_hat_[:, [0]]
    residual = df["y"].to_numpy()[:, None] - g0
    effect_signal = (treated_weight - control_weight) * residual
    effect = effect_signal.mean(axis=0)
    influence = effect_signal - treated_weight * effect
    expected_se = influence.std(axis=0, ddof=1) / np.sqrt(len(df))
    critical = norm.ppf(1 - result.alpha / 2)

    np.testing.assert_allclose(result.value, effect)
    np.testing.assert_allclose(model.psi_, influence, atol=1e-12)
    np.testing.assert_allclose(result.model_options["std_error"], expected_se)
    np.testing.assert_allclose(result.ci_lower_absolute, effect - critical * expected_se)
    np.testing.assert_allclose(result.ci_upper_absolute, effect + critical * expected_se)

    control_signal = treated_weight * g0 + control_weight * residual
    control_mean = control_signal.mean(axis=0)
    relative = 100.0 * effect / control_mean
    # The common treated-share denominator cancels in the relative effect.
    relative_influence = 100.0 * (effect_signal - effect / control_mean * control_signal) / control_mean
    relative_se = relative_influence.std(axis=0, ddof=1) / np.sqrt(len(df))

    assert result.control_mean_by_arm is not None
    np.testing.assert_allclose(result.control_mean_by_arm, control_mean)
    np.testing.assert_allclose(result.value_relative, relative)
    np.testing.assert_allclose(result.ci_lower_relative, relative - critical * relative_se)
    np.testing.assert_allclose(result.ci_upper_relative, relative + critical * relative_se)

    summary = result.summary()
    raw_control_mean = df.loc[df["d0"] == 1, "y"].mean()
    assert not np.allclose(result.control_mean_by_arm, raw_control_mean)
    for contrast in result.contrast_labels:
        assert summary.loc["control_mean", contrast] == f"{raw_control_mean:.4f}"


def test_multi_treatment_irm_atte_runs_on_small_synthetic_data():
    data = _make_multi_causal_data(n=210, seed=314)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=29,
    ).fit()

    atte = model.estimate(score="ATTE", diagnostic_data=False)

    assert atte.estimand == "ATTE"
    assert np.all(np.isfinite(atte.value))
    assert np.all(np.isfinite(atte.value_relative))


def test_multi_treatment_irm_atte_diagnostics_include_atte_sensitivity_and_effective_ipw():
    data = _make_selection_multi_causal_data(seed=777)
    model = MultiTreatmentIRM(
        data=data,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        normalize_ipw=True,
        random_state=19,
    ).fit()

    result = model.estimate(score="ATTE", diagnostic_data=True)
    diag = result.diagnostic_data

    assert diag is not None
    assert result.model_options["normalize_ipw_requested"] is True
    assert result.model_options["normalize_ipw_effective"] is False
    assert result.model_options["normalize_ipw"] is False
    assert model.normalize_ipw_effective_ is False
    assert diag.score == "ATTE"
    assert diag.normalize_ipw is False
    assert diag.sigma2 >= 0
    np.testing.assert_array_equal(diag.psi, model.psi_)
    for key in ("nu2", "psi_sigma2", "psi_nu2", "riesz_rep", "m_alpha"):
        assert np.isfinite(getattr(diag, key)).all()


def test_multi_treatment_irm_rejects_trimming_threshold_above_one_over_k():
    data = _make_multi_causal_data()
    model = MultiTreatmentIRM(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        trimming_threshold=0.34,  # K=3 -> must be < 1/3
    )
    with pytest.raises(ValueError, match="1/K"):
        model.fit()


def test_diagnostics_use_cached_x_without_reloading_dataframe(monkeypatch):
    data = _make_multi_causal_data(seed=55)
    model = MultiTreatmentIRM(
        data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
    ).fit()

    def _unexpected_get_df(*args, **kwargs):
        raise AssertionError("estimate() unexpectedly reloaded the dataframe")

    monkeypatch.setattr(CausalData, "get_df", _unexpected_get_df)
    result = model.estimate(score="ATE")

    assert result.diagnostic_data is not None
    np.testing.assert_allclose(result.diagnostic_data.x, model._X)


def test_fit_store_diagnostics_controls_payload_and_model_caches():
    data = _make_multi_causal_data(seed=17)
    model = MultiTreatmentIRM(
        data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
    ).fit(store_diagnostics=False)

    assert model._X is None
    assert model._y is not None
    assert model._d is not None
    assert model.m_hat_raw_ is None
    assert model.folds_ is None

    result = model.estimate(score="ATE")
    assert result.diagnostic_data is None
    assert np.all(np.isfinite(result.value))


def test_lightweight_mode_estimate_uses_cached_targets_without_reloading_dataframe(monkeypatch):
    data = _make_multi_causal_data(seed=29)
    model = MultiTreatmentIRM(
        data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
    ).fit(store_diagnostics=False)

    def _unexpected_get_df(*args, **kwargs):
        raise AssertionError("estimate() unexpectedly reloaded the dataframe")

    monkeypatch.setattr(CausalData, "get_df", _unexpected_get_df)
    result = model.estimate(score="ATE")

    assert result.diagnostic_data is None
    assert np.all(np.isfinite(result.value))


def test_lightweight_mode_matches_full_mode_on_unchanged_data():
    data = _make_multi_causal_data(seed=41)
    kwargs = dict(
        data=data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
        random_state=13,
    )

    result_full = MultiTreatmentIRM(**kwargs).fit(store_diagnostics=True).estimate(score="ATE")
    result_light = MultiTreatmentIRM(**kwargs).fit(store_diagnostics=False).estimate(score="ATE")

    np.testing.assert_allclose(result_light.value, result_full.value, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        result_light.model_options["std_error"],
        result_full.model_options["std_error"],
        rtol=1e-12,
        atol=0.0,
    )


def test_lightweight_mode_estimate_is_stable_after_data_reordering():
    data = _make_multi_causal_data(seed=1234)
    model = MultiTreatmentIRM(
        data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
    ).fit(store_diagnostics=False)

    first = model.estimate(score="ATE")
    data.df = data.df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    second = model.estimate(score="ATE")

    np.testing.assert_allclose(second.value, first.value, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        second.model_options["std_error"],
        first.model_options["std_error"],
        rtol=1e-12,
        atol=0.0,
    )


def test_lightweight_mode_legacy_reload_fallback_rejects_changed_data():
    data = _make_multi_causal_data(seed=4321)
    model = MultiTreatmentIRM(
        data,
        ml_g=DummyRegressor(strategy="mean"),
        ml_m=LogisticRegression(max_iter=1000),
        n_folds=3,
    ).fit(store_diagnostics=False)

    model._y = None
    model._d = None
    data.df = data.df.sample(frac=1.0, random_state=19).reset_index(drop=True)

    with pytest.raises(RuntimeError, match="changed after fit"):
        model.estimate(score="ATE")


def test_default_catboost_parallelism_is_reduced_only_for_internal_defaults(monkeypatch):
    class _FakeCatBoost(BaseEstimator):
        def __init__(
            self,
            *,
            thread_count: int = -1,
            verbose: bool = False,
            logging_level: str | None = None,
            allow_writing_files: bool = False,
            random_seed: int | None = None,
            loss_function: str | None = None,
        ):
            self.thread_count = thread_count
            self.verbose = verbose
            self.logging_level = logging_level
            self.allow_writing_files = allow_writing_files
            self.random_seed = random_seed
            self.loss_function = loss_function

    data = _make_multi_causal_data(seed=314)

    monkeypatch.setattr(multi_irm_module, "HAS_CATBOOST", True)
    monkeypatch.setattr(multi_irm_module, "CatBoostClassifier", _FakeCatBoost)
    monkeypatch.setattr(multi_irm_module, "CatBoostRegressor", _FakeCatBoost)

    model_defaults = MultiTreatmentIRM(data=data, n_jobs=2, random_state=11)
    model_defaults._configure_default_learner_parallelism()

    assert model_defaults._ml_g_is_default is True
    assert model_defaults._ml_m_is_default is True
    assert model_defaults.ml_g.get_params()["thread_count"] == 1
    assert model_defaults.ml_m.get_params()["thread_count"] == 1

    ml_g = _FakeCatBoost(thread_count=-1)
    ml_m = _FakeCatBoost(thread_count=-1)
    model_custom = MultiTreatmentIRM(
        data=data,
        ml_g=ml_g,
        ml_m=ml_m,
        n_jobs=2,
        random_state=11,
    )
    model_custom._configure_default_learner_parallelism()

    assert model_custom._ml_g_is_default is False
    assert model_custom._ml_m_is_default is False
    assert model_custom.ml_g.get_params()["thread_count"] == -1
    assert model_custom.ml_m.get_params()["thread_count"] == -1


def _fit_three_arm_example(outcomes, *, ml_g=None, normalize_ipw=False):
    arms = np.tile([0, 1, 2], 6)
    x = np.repeat(np.arange(1.0, 7.0), 3)
    df = pd.DataFrame({
        "c": arms == 0, "a": arms == 1, "b": arms == 2,
        "x": x, "y": outcomes(x, arms),
    })
    data = CausalData.from_df(
        df, outcome="y", treatment_names=["c", "a", "b"], control_treatment="c",
        confounders=["x"],
    )
    return IRM(
        data, ml_g=LinearRegression() if ml_g is None else ml_g,
        ml_m=DummyClassifier(strategy="uniform"), n_folds=3,
        random_state=10, normalize_ipw=normalize_ipw,
    ).fit()


@pytest.mark.parametrize("scale", [1.0, 1e-307])
def test_one_hot_relative_ate_has_zero_variance_for_proportional_arm_signals(scale):
    model = _fit_three_arm_example(lambda x, arms: (arms + 1) * x * scale)
    model.set_params(relative_baseline_min=0)
    result = model.estimate()
    np.testing.assert_allclose(result.value_relative, [100.0, 200.0])
    np.testing.assert_allclose(result.ci_lower_relative, result.value_relative, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.ci_upper_relative, result.value_relative, rtol=0, atol=1e-12)
    assert model.confint().index.tolist() == result.contrast_labels


def test_one_hot_hajek_has_zero_variance_for_constant_within_arm_residuals():
    model = _fit_three_arm_example(
        lambda x, arms: 3 + arms, ml_g=DummyRegressor(strategy="constant", constant=0),
        normalize_ipw=True,
    )
    result = model.estimate()
    np.testing.assert_allclose(result.value, [1.0, 2.0])
    np.testing.assert_array_equal(model.se, [0.0, 0.0])
    np.testing.assert_array_equal(result.p_value, [0.0, 0.0])
    np.testing.assert_allclose(result.value_relative, 100 * np.array([1.0, 2.0]) / 3)
    np.testing.assert_array_equal(result.ci_lower_relative, result.ci_upper_relative)
    np.testing.assert_array_equal(result.diagnostic_data.psi, np.zeros((18, 2)))


def test_one_hot_weak_baseline_leaves_absolute_inference_available():
    model = _fit_three_arm_example(lambda x, arms: x - 3.49 + arms)
    for score in ("ATE", "ATTE"):
        with pytest.warns(RuntimeWarning, match="baseline"):
            result = model.estimate(score)
        np.testing.assert_allclose(result.value, [1.0, 2.0])
        assert np.isfinite(result.ci_lower_absolute).all()
        assert np.isnan(result.value_relative).all()
        assert np.isnan(result.ci_lower_relative).all()


def test_one_hot_pointwise_and_bonferroni_decisions_are_explicit():
    rng = np.random.default_rng(1)
    model = _fit_three_arm_example(lambda x, arms: 3 + rng.normal(size=len(x)) + 0.4 * (arms == 1))
    result = model.estimate(diagnostic_data=False)
    assert 0.025 < result.p_value[0] < result.alpha
    assert result.ci_lower_absolute[0] > 0
    assert result.is_significant[0]
    assert not result.is_significant_bonferroni[0]
    legacy = result.model_dump(exclude={"is_significant_bonferroni"})
    legacy["is_significant"] = [True]
    restored = MultiCausalEstimate.model_validate(legacy)
    assert restored.is_significant == result.is_significant
    assert restored.is_significant_bonferroni == result.is_significant_bonferroni
    pd.testing.assert_frame_equal(restored.summary(), result.summary())

    explicit = result.model_dump()
    explicit["is_significant_bonferroni"] = [False]
    restored = MultiCausalEstimate.model_validate(explicit)
    assert restored.summary().loc["is_significant_bonferroni"].tolist() == [False, False]
    explicit["is_significant_bonferroni"] = [False, True, True]
    with pytest.raises(ValueError, match="is_significant_bonferroni.*length 2"):
        MultiCausalEstimate.model_validate(explicit).summary()


def test_one_hot_numeric_classifier_uses_conditional_class_mean_in_every_fold():
    model = _fit_three_arm_example(
        lambda x, arms: np.where(arms == 2, 9.0, np.where(x < 3, 10.0, 2.0)),
        ml_g=DummyClassifier(strategy="prior"),
    )
    for fold in np.unique(model.folds_):
        test = model.folds_ == fold
        for arm in range(3):
            y_train = model._y[(~test) & (model._d[:, arm] == 1)]
            np.testing.assert_allclose(model.g_hat_[test, arm], y_train.mean())


def test_multiclass_clipping_enforces_floor_on_simplex_and_matches_binary():
    p = np.array([[1.0, 0.0, 0.0], [0.60, 0.39, 0.01], [0.25, 0.5, 0.25]])
    expected = [[0.60, 0.20, 0.20], [0.505, 0.295, 0.20], p[-1]]
    projected = _trim_multiclass_propensity(p, 0.2)
    np.testing.assert_allclose(projected, expected)
    assert np.all(projected >= 0.2)
    np.testing.assert_allclose(projected.sum(axis=1), 1.0)
    binary = np.array([[.999, .001], [.001, .999], [.4, .6]])
    np.testing.assert_allclose(_trim_multiclass_propensity(binary, .2), np.clip(binary, .2, .8))


def test_one_hot_zero_clipping_preserves_rare_probabilities_and_rejects_boundaries():
    p = np.array([[0.7, 0.3 - 1e-15, 1e-15]])
    np.testing.assert_allclose(_trim_multiclass_propensity(p, 0.0), p, rtol=1e-14, atol=0)
    model = IRM(
        _make_multi_causal_data(), ml_g=DummyRegressor(),
        ml_m=DummyClassifier(strategy="most_frequent"), overlap_threshold=0, n_folds=3,
    )
    with pytest.raises(ValueError, match="strictly between"):
        model.fit()
