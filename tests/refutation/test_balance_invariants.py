"""Numerical and sample-alignment invariants for the public IRM balance report."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier, DummyRegressor

from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness.refutation import run_unconfoundedness_diagnostics


def _sample(scale, shift, second_feature=False):
    d = np.tile([0, 0, 1, 1], 40)
    v = np.tile([-1.0, 1.0, -1.0, 1.0], 40)
    frame = pd.DataFrame({"d": d, "x": scale * (v + shift * d),
                          "y": np.arange(len(d)) % 7 + 0.2 * d})
    names = ["x"]
    if second_feature:
        frame["z"] = v + d
        names.append("z")
    data = CausalData.from_df(frame, outcome="y", treatment="d", confounders=names)
    estimate = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="uniform"),
                   n_folds=2, random_state=10).fit().estimate()
    return data, estimate


@pytest.mark.parametrize(
    ("scale", "shift", "flag"),
    [(1e-9, 0.05, "GREEN"), (1e-16, 0.50, "RED"),
     (1e-200, 0.05, "GREEN"), (1e200, 0.50, "RED")],
)
def test_smd_is_invariant_to_units(scale, shift, flag):
    # A shift of delta between groups with unit variance gives SMD = abs(delta).
    data, estimate = _sample(scale, shift)
    report = run_unconfoundedness_diagnostics(data, estimate)
    assert report["balance"]["smd"].loc["x"] == pytest.approx(shift)
    assert report["balance"]["smd_unweighted"].loc["x"] == pytest.approx(shift)
    assert report["overall_flag"] == flag


def test_missing_x_keeps_the_fitted_feature_names_and_values_together():
    data, estimate = _sample(1.0, 0.05, second_feature=True)
    saved = estimate.model_copy(update={
        "diagnostic_data": estimate.diagnostic_data.model_copy(update={"x": None})
    })
    external = CausalData.from_df(data.df, outcome="y", treatment="d", confounders=["z", "x"])
    smd = run_unconfoundedness_diagnostics(external, saved)["balance"]["smd"]
    assert smd.to_dict() == pytest.approx({"x": 0.05, "z": 1.0})


@pytest.mark.parametrize("include_magnitude", [False, True])
def test_mean_balance_can_coexist_with_known_confounding(include_magnitude):
    # Both treatment groups contain both signs and magnitudes. P(D=1|abs(X))
    # is 0.1 at magnitude 1 and 0.9 at magnitude 3. Y(1) = Y(0) = X**2.
    d = np.repeat([0, 1], 100)
    x = np.concatenate([np.repeat([-1., 1., -3., 3.], counts)
                        for counts in ([45, 45, 5, 5], [5, 5, 45, 45])])
    frame = pd.DataFrame({"d": d, "x": x, "magnitude": np.abs(x), "y": x**2})
    names = ["x", "magnitude"] if include_magnitude else ["x"]
    data = CausalData.from_df(frame, outcome="y", treatment="d", confounders=names)
    estimate = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="uniform"),
                   n_folds=2, random_state=10).fit().estimate()
    report = run_unconfoundedness_diagnostics(data, estimate)
    assert report["balance"]["smd"].loc["x"] == pytest.approx(0.0, abs=1e-14)
    if include_magnitude:
        assert report["balance"]["smd"].loc["magnitude"] == pytest.approx(8 / 3)
        assert report["overall_flag"] == "RED"
    else:
        assert report["overall_flag"] == "GREEN"
    assert estimate.value == pytest.approx(6.4)


class TinyPropensity(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.arange(2)
        return self

    def predict_proba(self, X):
        p = np.where(X[:, 0] < 0, 1e-14, 1e-12)
        return np.column_stack((1 - p, p))


@pytest.mark.parametrize("one_hot", [False, True])
def test_balance_uses_fitted_probabilities_when_clipping_is_disabled(one_hot):
    d = np.tile([0, 0, 1, 1], 25)
    x = np.tile([-1.0, 1.0, -1.0, 1.0], 25)
    df = pd.DataFrame({"x": x, "y": 3 + np.sin(np.arange(len(x))), "t": d, "c": 1 - d})
    roles = {"treatment_names": ["c", "t"], "control_treatment": "c"} if one_hot else {"treatment": "t"}
    data = CausalData.from_df(df, outcome="y", confounders=["x"], **roles)
    model = IRM(
        data, ml_m=TinyPropensity(), ml_g=DummyRegressor(), n_folds=4,
        random_state=42, overlap_threshold=0,
    ).fit()
    report = run_unconfoundedness_diagnostics(data, model.estimate())

    p = model.m_hat_[:, 1] if one_hot else model.m_hat_
    w0, w1 = (1 - d) / (1 - p), d / p
    mu0, mu1 = np.average(x, weights=w0), np.average(x, weights=w1)
    var0 = np.average((x - mu0)**2, weights=w0)
    var1 = np.average((x - mu1)**2, weights=w1)
    expected_smd = abs(mu1 - mu0) / np.sqrt((var0 + var1) / 2)
    assert expected_smd == pytest.approx(1.35980544284)
    assert report["balance"]["smd_max"] == pytest.approx(expected_smd)
    assert report["overall_flag"] == "RED"
