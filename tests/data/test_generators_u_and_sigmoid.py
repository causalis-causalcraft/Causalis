import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from causalis.dgp import CausalDatasetGenerator, _sigmoid


def test_sigmoid_supports_ndarrays_and_bounds():
    z = np.array([
        [-1e6, -100.0, -10.0, 0.0, 10.0, 100.0, 1e6],
        [-50.0, -1.0, 0.0, 1.0, 50.0, 1000.0, -1000.0],
    ], dtype=float)
    s = _sigmoid(z)
    assert s.shape == z.shape
    assert np.all(np.isfinite(s))
    assert np.all((s > 0.0) & (s < 1.0))
    # Monotone in each row where z is increasing
    assert np.all(np.diff(s[0]) > 0)
    # Repeating an extreme logit in a batch must preserve its probability.
    for logit in (-1e6, 100.0):
        np.testing.assert_array_equal(_sigmoid(np.full(4, logit)), np.full(4, _sigmoid(logit)))


def test_g_columns_marginalize_over_u_for_binary_when_u_strength_y_nonzero():
    # No X, no treatment effect; only intercept and U -> g0 == g1 constant across rows
    gen = CausalDatasetGenerator(
        theta=0.0,
        beta_y=None,
        beta_d=None,
        alpha_y=0.3,
        alpha_d=0.0,
        sigma_y=1.0,
        outcome_type="binary",
        k=0,
        u_strength_d=0.0,
        u_strength_y=1.0,
        seed=123,
    )
    n = 5000
    df = gen.generate(n)

    # g0 and g1 should be constant across rows (no X), hence zero variance
    assert np.allclose(df["g0"].to_numpy(), df["g0"].iloc[0])
    assert np.allclose(df["g1"].to_numpy(), df["g1"].iloc[0])

    # oracle_nuisance should agree with the dataset's g0/g1
    m_fn, g0_fn, g1_fn = gen.oracle_nuisance()
    g0_theory = g0_fn(np.empty((0,), dtype=float))
    g1_theory = g1_fn(np.empty((0,), dtype=float))
    assert abs(df["g0"].mean() - g0_theory) < 1e-6
    assert abs(df["g1"].mean() - g1_theory) < 1e-6


@pytest.mark.parametrize("alpha_y,u_strength_y,u_strength_zi", [(1.1, 0.8, 0.6), (15.0, -3.0, 4.0)])
def test_tweedie_g_columns_marginalize_over_u_when_latent_u_enters_zi_and_y(alpha_y, u_strength_y, u_strength_zi):
    theta = 0.4
    tau_zi = 0.25
    alpha_zi = -0.3

    gen = CausalDatasetGenerator(
        theta=theta,
        tau_zi=lambda X: np.full(X.shape[0], tau_zi, dtype=float),
        beta_y=None,
        beta_d=None,
        alpha_y=alpha_y,
        alpha_zi=alpha_zi,
        outcome_type="tweedie",
        pos_dist="gamma",
        gamma_shape=2.0,
        k=0,
        u_strength_d=0.0,
        u_strength_y=u_strength_y,
        u_strength_zi=u_strength_zi,
        include_oracle=True,
        seed=321,
    )
    df = gen.generate(2000)

    # No X, so oracle columns should be row-constant.
    assert np.allclose(df["g0"].to_numpy(), df["g0"].iloc[0])
    assert np.allclose(df["g1"].to_numpy(), df["g1"].iloc[0])

    def reference(d):
        location = alpha_y + d * theta
        gate = alpha_zi + d * tau_zi
        cuts = np.clip([(-20 - location) / u_strength_y, (20 - location) / u_strength_y], -12, 12)

        def integrand(u):
            amount = np.exp(np.clip(location + u_strength_y * u, -20, 20))
            return expit(gate + u_strength_zi * u) * amount * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)

        return quad(integrand, -12, 12, points=cuts, epsabs=1e-12)[0]

    for arm in (0, 1):
        np.testing.assert_allclose(df[f"g{arm}"], reference(arm), rtol=1e-9)


@pytest.mark.parametrize("family", ["poisson", "gamma"])
@pytest.mark.parametrize("strength", [4.0, -45.0])
def test_clipped_log_link_oracles_match_integration_across_saturation(family, strength):
    g = CausalDatasetGenerator(k=0, outcome_type=family, theta=1.0, u_strength_y=strength, seed=42)
    df = g.generate(3)
    for arm in (0, 1):
        cuts = np.clip([(-20 - arm) / strength, (20 - arm) / strength], -12, 12)
        mean, _ = quad(
            lambda u: np.exp(np.clip(arm + strength * u, -20, 20) - 0.5 * u**2) / np.sqrt(2 * np.pi),
            -12, 12, points=cuts, epsrel=1e-12,
        )
        np.testing.assert_allclose(df[f"g{arm}"], mean, rtol=1e-10)


def test_steep_logistic_oracles_refine_the_default_order():
    g = CausalDatasetGenerator(
        k=0, outcome_type="binary", alpha_d=2, u_strength_d=10,
        alpha_y=2, u_strength_y=10, theta=0, seed=42,
    )
    df = g.generate(3)
    expected, _ = quad(
        lambda u: expit(2 + 10 * u) * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi), -12, 12,
    )
    for column in ("m", "g0", "g1"):
        np.testing.assert_allclose(df[column], expected, atol=1e-10)
