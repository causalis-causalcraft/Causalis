import numpy as np
import pandas as pd
import pytest

from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from causalis.dgp.causaldata import CausalData
from causalis.scenarios.unconfoundedness.model import IRM


def _make_linear_cd(n=600, seed=0, baseline=1.5, tau=0.8, noise=0.5):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = 0.4 * x1 - 0.2 * x2
    p = 1.0 / (1.0 + np.exp(-logits))
    d = rng.binomial(1, p)
    y = baseline + tau * d + 0.5 * x1 - 0.3 * x2 + rng.normal(scale=noise, size=n)
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    return df


def test_relative_ci_delta_method_matches_formula_with_weights():
    df = _make_linear_cd(n=700, seed=42, baseline=2.0, tau=0.6, noise=0.4)
    rng = np.random.default_rng(42)
    weights = 0.5 + rng.random(len(df))
    cd = CausalData(df=df, treatment="d", outcome="y", confounders=["x1", "x2"])

    irm = IRM(
        data=cd,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        weights=weights,
        random_state=7,
    )
    res = irm.fit().estimate(score="ATE", alpha=0.1)

    n = len(df)
    w, w_bar = irm._get_weights(n=n, m_hat_adj=irm.m_hat_, d=irm._d, score="ATE")
    y = irm._y
    d = irm._d
    u0 = y - irm.g0_hat_
    _, h0 = irm._normalize_ipw_terms(d, irm.m_hat_, score="ATE", warn=False)
    psi_mu_c = w * irm.g0_hat_ + w_bar * (u0 * h0)
    mu_c = float(np.mean(psi_mu_c))
    tau_rel_expected = 100.0 * irm.coef_[0] / mu_c

    assert np.isclose(res.value_relative, tau_rel_expected, rtol=1e-10, atol=1e-12)

    IF_mu = psi_mu_c - w * mu_c
    IF_rel = 100.0 * (irm.psi_ / mu_c - (irm.coef_[0] * IF_mu) / (mu_c ** 2))
    var_rel = float(np.var(IF_rel, ddof=1)) / n
    se_rel = float(np.sqrt(max(var_rel, 0.0)))
    z = norm.ppf(1 - 0.1 / 2.0)
    ci_low_expected = tau_rel_expected - z * se_rel
    ci_high_expected = tau_rel_expected + z * se_rel
    if ci_low_expected > ci_high_expected:
        ci_low_expected, ci_high_expected = ci_high_expected, ci_low_expected

    assert np.isclose(res.ci_lower_relative, ci_low_expected, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.ci_upper_relative, ci_high_expected, rtol=1e-10, atol=1e-10)


def test_relative_ci_guardrail_warns_and_sets_nan():
    df = _make_linear_cd(n=400, seed=11, baseline=1e-6, tau=0.2, noise=1e-6)
    cd = CausalData(df=df, treatment="d", outcome="y", confounders=["x1", "x2"])

    irm = IRM(
        data=cd,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        relative_baseline_min=1e-2,
        random_state=11,
    )

    with pytest.warns(RuntimeWarning, match="Relative effect baseline"):
        res = irm.fit().estimate(score="ATE")

    assert np.isnan(res.value_relative)
    assert np.isnan(res.ci_lower_relative)
    assert np.isnan(res.ci_upper_relative)


def test_relative_ci_ordered_when_baseline_negative():
    df = _make_linear_cd(n=500, seed=21, baseline=-2.5, tau=0.4, noise=0.5)
    cd = CausalData(df=df, treatment="d", outcome="y", confounders=["x1", "x2"])

    irm = IRM(
        data=cd,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(max_iter=2000),
        n_folds=3,
        random_state=21,
    )
    res = irm.fit().estimate(score="ATE", alpha=0.05)

    w, w_bar = irm._get_weights(n=len(df), m_hat_adj=irm.m_hat_, d=irm._d, score="ATE")
    y = irm._y
    d = irm._d
    u0 = y - irm.g0_hat_
    _, h0 = irm._normalize_ipw_terms(d, irm.m_hat_, score="ATE", warn=False)
    psi_mu_c = w * irm.g0_hat_ + w_bar * (u0 * h0)
    mu_c = float(np.mean(psi_mu_c))

    assert mu_c < 0.0
    assert res.ci_lower_relative <= res.ci_upper_relative


@pytest.mark.parametrize("normalize_ipw", [False, True])
def test_weighted_ate_influence_matches_empirical_mass_perturbations(normalize_ipw):
    from causalis.scenarios.unconfoundedness.refutation.score.score_validation import run_score_diagnostics

    df = _make_linear_cd(n=80, seed=123, baseline=4.0)
    cd = CausalData(df=df, treatment="d", outcome="y", confounders=["x1", "x2"])
    d, y = df.d.to_numpy(), df.y.to_numpy()
    weight = 1.0 + (df.x1.to_numpy() > 0) + 0.3 * d
    weight_bar = weight - 0.3 * d + 0.15
    model = IRM(
        cd, ml_g=LinearRegression(), ml_m=LogisticRegression(),
        weights={"weights": weight, "weights_bar": weight_bar},
        normalize_ipw=normalize_ipw, n_folds=3, random_state=10,
    ).fit()
    result = model.estimate()
    n = len(df)
    mass = np.full(n, 1 / n)
    g0, g1 = model.g0_hat_, model.g1_hat_
    ipw1, ipw0 = d / model.m_hat_, (1 - d) / (1 - model.m_hat_)

    def estimates(probabilities):
        h1, h0 = ipw1, ipw0
        if normalize_ipw:
            h1, h0 = ipw1 / (probabilities @ ipw1), ipw0 / (probabilities @ ipw0)
        mu0 = probabilities @ (weight * g0 + weight_bar * (y - g0) * h0)
        mu1 = probabilities @ (weight * g1 + weight_bar * (y - g1) * h1)
        return np.array([(mu1 - mu0) / (probabilities @ weight), 100 * (mu1 - mu0) / mu0])

    expected = estimates(mass)
    np.testing.assert_allclose([result.value, result.value_relative], expected)
    influences = []
    step = 1e-6
    for row in range(n):
        direction = -mass.copy()
        direction[row] += 1
        influences.append((estimates(mass + step * direction) - estimates(mass - step * direction)) / (2 * step))
    influences = np.asarray(influences)
    np.testing.assert_allclose(model.psi_, influences[:, 0], atol=1e-8)
    np.testing.assert_allclose([model.se[0], model.se_relative_[0]], influences.std(axis=0, ddof=1) / np.sqrt(n))
    assert not result.model_options["se_approx_hajek"]
    assert not result.model_options["se_approx_weight_norm"]
    diagnostic = result.diagnostic_data.model_copy(update={"psi": None})
    recomputed = run_score_diagnostics(cd, result.model_copy(update={"diagnostic_data": diagnostic}))
    assert recomputed["influence_diagnostics"]["se_plugin"] == pytest.approx(model.se[0])


def test_iid_wald_p_value_retains_probability_in_far_tail():
    model = IRM()
    _, _, _, statistic, p_value, *_ = model._solve_moment_equation(
        psi_a=-np.ones(2), psi_b=np.array([8.0, 10.0]), alpha=0.05,
    )
    assert statistic == 9.0
    assert p_value == norm.sf(9.0) * 2 > 0


def test_relative_influence_avoids_squaring_tiny_nonzero_baseline():
    model = IRM(relative_baseline_min=0)
    n = 4
    influence = 1e-200 * np.array([-1., 1., -1., 1.])
    _, relative, lower, upper, se = model._compute_relative_effect_stats(
        theta_hat=2e-200, IF=influence, w=np.ones(n), w_bar=np.ones(n),
        g0_hat=np.full(n, 1e-200), u0=np.zeros(n), h0=np.ones(n),
        z=norm.ppf(.975), score="ATE",
    )
    assert relative == pytest.approx(200)
    assert se == pytest.approx(100 / np.sqrt(3))
    assert np.isfinite([lower, upper]).all()
