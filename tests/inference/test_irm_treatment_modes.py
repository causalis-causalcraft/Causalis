import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.utils.validation import check_is_fitted

from causalis.data_contracts import CausalData, CausalEstimate, MultiCausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.scenarios.multi_unconfoundedness import MultiTreatmentIRM
from causalis.scenarios.unconfoundedness import IRM


@pytest.fixture
def samples():
    rng = np.random.default_rng(42)
    labels = rng.permutation(np.arange(180) % 3)
    x = rng.normal(size=len(labels))
    df = pd.DataFrame({
        "y": 2 + x + (labels == 1) * (1 + x) - 0.5 * (labels == 2) + rng.normal(size=len(x)),
        "x": x, "z": rng.normal(size=len(x)), "control": labels == 0,
        "a": labels == 1, "b": labels == 2, "id": rng.permutation(len(x)) + 1000,
        "cluster": np.arange(len(x)) // 6,
    }, index=pd.Index(np.arange(len(x))[::-1], name="visit"))
    roles = dict(outcome="y", confounders=["x", "z"], user_id="id")
    one_hot = dict(treatment_names=["b", "control", "a"], control_treatment="control", **roles)
    return (
        CausalData.from_df(df, treatment="a", **roles),
        CausalData.from_df(df, **one_hot), MultiCausalData.from_df(df, **one_hot),
    )


def learner_options(*, normalize_ipw=True):
    return dict(ml_g=LinearRegression(), ml_m=LogisticRegression(max_iter=200),
                n_folds=3, n_jobs=1, random_state=121, normalize_ipw=normalize_ipw)


@pytest.mark.parametrize("at_construction, legacy_input", [(False, False), (True, False), (True, True)])
def test_unified_irm_matches_legacy_arm_effects(samples, at_construction, legacy_input):
    _, one_hot, legacy = samples
    expected_model = MultiTreatmentIRM(legacy, trimming_threshold=0.02, **learner_options()).fit()
    data = legacy if legacy_input else one_hot
    model = IRM(data if at_construction else None, overlap_threshold=0.02, **learner_options())
    assert model.fit(None if at_construction else data) is model
    for score in ("ATE", "ATTE"):
        expected = expected_model.estimate(score=score, alpha=0.10)
        actual = model.estimate(score=score, alpha=0.10)
        assert isinstance(actual, MultiCausalEstimate)
        assert actual.model == "IRM"
        assert expected.model == "MultiTreatmentIRM"
        assert actual.estimand == expected.estimand == score
        assert actual.outcome == "y" and actual.confounders == ["x", "z"]
        assert actual.treatment == ["control", "b", "a"]
        assert actual.contrast_labels == ["b vs control", "a vs control"]
        assert (actual.n_control, actual.n_treated) == (60, 120)
        np.testing.assert_array_equal(actual.n_treated_by_arm, [60, 60])
        for field in ("value", "value_relative", "p_value", "ci_lower_absolute",
                      "ci_upper_absolute", "ci_lower_relative", "ci_upper_relative"):
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=1e-12)
        pd.testing.assert_frame_equal(model.confint(), expected_model.confint())
        np.testing.assert_allclose(model.se, expected_model.se, rtol=1e-12)
        np.testing.assert_allclose(model.orth_signal, expected_model.orth_signal, rtol=1e-12)
        for key in ("m_hat", "g_hat", "folds"):
            np.testing.assert_array_equal(model.diagnostics_[key], expected_model.diagnostics_[key])
        wider = model.confint(alpha=0.01)
        assert (wider.iloc[:, 0] < actual.ci_lower_absolute).all()
        assert (wider.iloc[:, 1] > actual.ci_upper_absolute).all()


def test_multi_estimate_uses_compact_fit_time_data_and_labels(samples, monkeypatch):
    _, one_hot, _ = samples

    def unexpected_copy(*args, **kwargs):
        pytest.fail("IRM requested a public copying accessor during fit or estimate.")

    monkeypatch.setattr(CausalData, "treatment", property(unexpected_copy))
    monkeypatch.setattr(CausalData, "treatments", property(unexpected_copy))
    monkeypatch.setattr(CausalData, "get_df", unexpected_copy)
    model = IRM(**learner_options()).fit(one_hot, store_diagnostics=False)
    before = model.estimate()
    assert model._X is None and model.m_hat_raw_ is None
    assert model._d.dtype.itemsize == 1
    assert before.diagnostic_data is None
    one_hot.df = one_hot.df.iloc[::-1].copy()
    one_hot.treatment_names[:] = ["a", "control", "b"]
    one_hot.confounders_names[:] = ["z"]
    one_hot.outcome_name = "z"
    after = model.estimate()
    np.testing.assert_array_equal(after.value, before.value)
    assert after.contrast_labels == before.contrast_labels
    assert after.outcome == before.outcome
    assert after.confounders == before.confounders
    assert after.treatment == before.treatment


def test_two_indicator_columns_return_one_named_vector_contrast(samples):
    _, data, _ = samples
    two_arms = CausalData.from_df(
        data.df.loc[data.df["b"] == 0], treatment_names=["a", "control"],
        control_treatment="control", outcome="y", confounders=["x", "z"],
    )
    estimate = IRM(two_arms, **learner_options()).fit().estimate()
    assert isinstance(estimate, MultiCausalEstimate)
    assert estimate.value.shape == estimate.ci_lower_absolute.shape == (1,)
    assert estimate.contrast_labels == ["a vs control"]


def test_subgroup_results_identify_the_estimator_and_preserve_legacy_values(samples):
    _, one_hot, legacy = samples
    groups = pd.Series(np.arange(len(one_hot.df)) % 2, index=one_hot.user_id)
    unified = IRM(one_hot, **learner_options()).fit()
    previous = MultiTreatmentIRM(legacy, **learner_options()).fit()
    for score in ("GATE", "GATET"):
        actual = unified.estimate(score, groups=groups, diagnostic_data=False)
        expected = previous.estimate(score, groups=groups, diagnostic_data=False)
        assert actual.model == "IRM" and expected.model == "MultiTreatmentIRM"
        assert actual.diagnostic_data is None
        assert actual.for_treatment("a").model == "IRM"
        np.testing.assert_allclose(actual.values, expected.values)
        np.testing.assert_allclose(actual.covariance, expected.covariance)


@pytest.mark.parametrize("bad_value", [0.0, 1.5, np.nan])
def test_multi_fit_rejects_mutated_indicator_before_cast(samples, bad_value):
    _, data, _ = samples
    data.df["control"] = data.df["control"].astype(float)
    row_index = data.df.index[data.df["control"].eq(1)][0]
    data.df.loc[row_index, "control"] = bad_value
    with pytest.raises(ValueError):
        IRM(**learner_options()).fit(data)


def test_multi_fit_checks_control_still_matches_first_arm(samples):
    _, data, _ = samples
    data.treatment_names.reverse()
    with pytest.raises(ValueError, match="(?i)control"):
        IRM(**learner_options()).fit(data)


@pytest.mark.parametrize("options, field", [
    ({"weights": np.ones(180)}, "weights"),
    ({"overlap_policy": "drop"}, "drop|overlap"),
    ({"overlap_threshold": 0.34}, "threshold|1/K"),
])
def test_multi_fit_rejects_unsupported_options(samples, options, field):
    _, data, _ = samples
    with pytest.raises((ValueError, NotImplementedError), match=field):
        IRM(**learner_options(), **options).fit(data)


def test_multi_fit_rejects_clustered_data(samples):
    _, multi, _ = samples
    frame = multi.df.assign(cluster=np.arange(len(multi.df)) // 6)
    clustered = CausalData.from_df(frame, treatment_names=multi.treatment_names,
                                   control_treatment=multi.control_treatment, outcome=multi.outcome_name,
                                   confounders=multi.confounders, cluster="cluster")
    with pytest.raises((ValueError, NotImplementedError), match="(?i)cluster"):
        IRM(**learner_options()).fit(clustered)


def test_refit_switches_modes_and_invalidates_old_inference(samples):
    binary, multi, _ = samples
    model = IRM(binary, **learner_options(normalize_ipw=False))
    for data, result_type in ((binary, CausalEstimate), (multi, MultiCausalEstimate), (binary, CausalEstimate)):
        assert model.fit(data) is model
        check_is_fitted(model, attributes=["m_hat_"])
        with pytest.raises(NotFittedError):
            model.confint()
        result = model.estimate()
        assert isinstance(result, result_type)
        assert model.confint().shape == ((2, 2) if data is multi else (1, 2))
        fresh = clone(model)
        assert type(fresh) is IRM and fresh.n_folds == 3
        with pytest.raises(NotFittedError):
            fresh.estimate()
        np.testing.assert_allclose(fresh.fit().estimate().value, result.value)

    model.set_params(n_folds=len(multi.df))
    with pytest.raises(ValueError):
        model.fit(multi)
    with pytest.raises(NotFittedError):
        model.estimate()
    with pytest.raises(NotFittedError):
        model.confint()


def test_setting_learners_replaces_defaults_before_multi_fit(samples):
    _, data, _ = samples
    model = IRM(data, n_folds=3, random_state=121, n_jobs=1)
    outcome = LinearRegression()
    propensity = LogisticRegression(max_iter=200)
    model.set_params(ml_g=outcome, ml_m=propensity)
    assert model.fit().ml_m is propensity
    assert model.ml_g is outcome
    np.testing.assert_allclose(clone(model).fit().estimate().value, model.estimate().value)
