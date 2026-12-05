"""Score diagnostics must track refits, empirical ratios and outcome units."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness.refutation import plot_influence_instability, run_score_diagnostics


class FeaturePropensity(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.column_stack((1.0 - X[:, 0], X[:, 0]))


def _binary_estimate(threshold, policy="clip", score="ATE", clustered=False, weighted=False):
    p = np.tile([.02, .08, .20, .35, .50, .65, .80, .92, .98], 8)
    d = np.tile([0, 1], p.size // 2)
    y = 4 + .4 * d + p**2 + np.random.default_rng(42).normal(size=len(d))
    frame = pd.DataFrame({"p": p, "d": d, "y": y, "cluster": np.repeat(np.arange(12), 6)})
    data = CausalData(df=frame, outcome="y", treatment="d", confounders=["p"],
                      cluster="cluster" if clustered else None)
    model = IRM(data, ml_g=DummyRegressor(), ml_m=FeaturePropensity(),
                n_folds=3, random_state=8, overlap_threshold=threshold, overlap_policy=policy,
                weights=1 + p if weighted else None, normalize_ipw=weighted)
    return data, model.fit().estimate(score=score)


@pytest.mark.parametrize("policy,threshold", [("clip", .45), ("clip", .01), ("drop", .25)])
@pytest.mark.parametrize("score,clustered,weighted", [
    ("ATE", False, False), ("ATE", True, True), ("ATTE", True, False),
])
def test_binary_threshold_override_matches_fit_at_requested_threshold(policy, threshold, score, clustered, weighted):
    data, original = _binary_estimate(.10, policy, score, clustered, weighted)
    actual = run_score_diagnostics(data, original, overlap_threshold=threshold)
    _, refit = _binary_estimate(threshold, policy, score, clustered, weighted)
    expected = run_score_diagnostics(data, refit)
    assert not actual["meta"]["used_estimator_psi"]
    assert actual["max_shift"] == pytest.approx(expected["max_shift"])
    pd.testing.assert_frame_equal(actual["fold_table"], expected["fold_table"])
    pd.testing.assert_frame_equal(actual["orthogonality_derivatives"], expected["orthogonality_derivatives"])
    observed = actual["influence_diagnostics"]
    target = expected["influence_diagnostics"]
    assert observed["se_plugin"] == pytest.approx(target["se_plugin"])
    pd.testing.assert_frame_equal(observed["top_influential"], target["top_influential"])

    alternate_plot = plot_influence_instability(original, overlap_threshold=threshold, top_k=5, dpi=35)
    refit_plot = plot_influence_instability(refit, top_k=5, dpi=35)
    try:
        np.testing.assert_allclose([b.get_width() for b in alternate_plot.axes[0].patches],
                                   [b.get_width() for b in refit_plot.axes[0].patches])
    finally:
        plt.close(alternate_plot)
        plt.close(refit_plot)


def test_restoring_discarded_rows_or_raw_propensities_requires_original_predictions():
    _, dropped = _binary_estimate(.1, policy="drop")
    _, clipped = _binary_estimate(.1)
    clipped = clipped.model_copy(update={"diagnostic_data": clipped.diagnostic_data.model_copy(
        update={"m_hat_raw": None})})
    for estimate, expected in ((dropped, "discarded rows"), (clipped, "m_hat_raw")):
        with pytest.raises(ValueError, match=expected):
            run_score_diagnostics(None, estimate, overlap_threshold=.01)
        with pytest.raises(ValueError, match=expected):
            plot_influence_instability(estimate, overlap_threshold=.01)


def test_one_hot_atte_derivative_se_includes_estimated_arm_share():
    labels = np.repeat([0, 1, 2], [24, 3, 3])
    d = np.eye(3)[labels]
    x = np.arange(len(d)) / len(d)
    data = _one_hot_dataset(labels, x, 2 + labels + x)
    estimate = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="uniform"),
                   n_folds=3, random_state=9).fit().estimate(score="ATTE")
    report = run_score_diagnostics(None, estimate, n_basis_funcs=1)
    row = report["orthogonality_derivatives"].query("comparison == 'a vs c'").iloc[0]

    # Differentiate each empirical ratio along every row's contamination path.
    probabilities = np.full(len(d), 1 / len(d))
    diag = estimate.diagnostic_data
    odds = diag.m_hat[:, 1] / diag.m_hat[:, 0]
    control_residual = d[:, 0] * (diag.y.ravel() - diag.g_hat[:, 0]) / diag.m_hat[:, 0]
    numerators = {"g0": d[:, 0] * odds - d[:, 1],
                  "mk": -control_residual, "m0": control_residual * odds}
    for nuisance, numerator in numerators.items():
        def derivative(mass):
            return (mass @ numerator) / (mass @ d[:, 1])

        assert row[f"d_{nuisance}"] == pytest.approx(derivative(probabilities))
        eps = 1e-6
        numerical_if = []
        for i in range(len(d)):
            delta = -probabilities.copy()
            delta[i] += 1
            numerical_if.append((derivative(probabilities + eps * delta)
                                 - derivative(probabilities - eps * delta)) / (2 * eps))
        assert row[f"se_{nuisance}"] == pytest.approx(np.std(numerical_if, ddof=1) / np.sqrt(len(d)))


def _one_hot_dataset(labels, x, y):
    d = np.eye(3)[labels]
    frame = pd.DataFrame({"c": d[:, 0], "a": d[:, 1], "b": d[:, 2], "x": x, "y": y})
    return CausalData(df=frame, treatment_names=["c", "a", "b"], control_treatment="c",
                      outcome="y", confounders=["x"])


def test_one_hot_atte_override_uses_new_effect_for_influence():
    rng = np.random.default_rng(12)
    labels = rng.permutation(np.tile(np.arange(3), 60))
    x = rng.normal(size=len(labels))
    y = 2.0 + labels + .8 * x + rng.normal(size=len(labels))
    data = _one_hot_dataset(labels, x, y)

    def estimate(threshold):
        return IRM(data, ml_g=DummyRegressor(), ml_m=DecisionTreeClassifier(random_state=7),
                   n_folds=3, random_state=8, overlap_threshold=threshold).fit().estimate(score="ATTE")

    overridden = run_score_diagnostics(None, estimate(.01), overlap_threshold=.25)
    expected = estimate(.25).model_options["std_error"]
    np.testing.assert_allclose(overridden["influence_diagnostics"]["by_comparison"]["se_plugin"],
                               expected, rtol=1e-12)


def test_one_hot_kurtosis_and_grade_are_invariant_to_outcome_units():
    labels = np.tile(np.arange(3), 100)
    x = np.random.default_rng(42).normal(size=len(labels))
    y = 1.0 + .5 * labels
    y[0] += 30.0

    def report(scale):
        data = _one_hot_dataset(labels, x, scale * y)
        effect = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(strategy="uniform"),
                     n_folds=3, random_state=9).fit().estimate()
        return run_score_diagnostics(None, effect)

    original, scaled = report(1), report(1e-5)
    original_kurtosis = original["influence_diagnostics"]["by_comparison"]["kurtosis"]
    scaled_kurtosis = scaled["influence_diagnostics"]["by_comparison"]["kurtosis"]
    np.testing.assert_allclose(original_kurtosis, scaled_kurtosis, rtol=1e-10)
    original_shift = original["fold_stability"]["by_comparison"]
    scaled_shift = scaled["fold_stability"]["by_comparison"]
    np.testing.assert_allclose(original_shift["max_shift"] * 1e-5, scaled_shift["max_shift"], rtol=1e-10)
    np.testing.assert_allclose(
        original_shift["max_shift_standardized"], scaled_shift["max_shift_standardized"], rtol=1e-10,
    )
    assert original["flags_by_comparison"]["max_shift"].equals(scaled["flags_by_comparison"]["max_shift"])
    assert original["flags_by_comparison"]["overall_flag"].equals(
        scaled["flags_by_comparison"]["overall_flag"])
