import numpy as np
import pytest

from causalis.dgp.causaldata import CausalDatasetGenerator
from causalis.dgp.multicausaldata import MultiCausalDatasetGenerator


@pytest.mark.parametrize("family", ["continuous", "binary", "poisson", "gamma"])
def test_binary_design_is_the_two_arm_case(family):
    def effect(x):
        return 0.15 * x[:, 0]

    parameters = dict(
        k=2, seed=123, outcome_type=family, theta=0.3,
        alpha_d=-0.4, beta_d=np.array([0.2, -0.6]), u_strength_d=0.7,
        alpha_y=0.15, beta_y=np.array([-0.3, 0.1]), u_strength_y=0.5,
    )
    # The binary API defines the whole shift in tau. Multi-arm tau adds to theta.
    binary = CausalDatasetGenerator(tau=lambda x: 0.3 + effect(x), **parameters).generate(200)
    multi = MultiCausalDatasetGenerator(n_treatments=2, tau=effect, **parameters).generate(200)
    for binary_column, multi_column in (
        ("x1", "x1"), ("x2", "x2"), ("m", "m_d_1"), ("m_obs", "m_obs_d_1"),
        ("g0", "g_d_0"), ("g1", "g_d_1"), ("cate", "cate_d_1"), ("tau_link", "tau_link_d_1"),
    ):
        np.testing.assert_allclose(binary[binary_column], multi[multi_column], rtol=1e-13, atol=1e-14)


def test_rare_arms_can_be_absent_from_the_sample():
    generator = MultiCausalDatasetGenerator(n_treatments=3, k=1, alpha_d=[-8, -8], seed=3)
    frame = generator.generate(n=3)
    np.testing.assert_array_equal(frame[["d_0", "d_1", "d_2"]].sum(), [3, 0, 0])
    expected = np.exp([0, -8, -8])
    np.testing.assert_allclose(frame[["m_d_0", "m_d_1", "m_d_2"]].mean(), expected / expected.sum())
    with pytest.raises(ValueError, match="constant"):
        generator.to_multicausal_data(n=2)


@pytest.mark.parametrize(
    "slope,latent",
    [(100., [0., 0., 0.]), (0.5, [0., 2., -1.8])],
)
def test_calibration_matches_marginal_propensities(slope, latent):
    generator = MultiCausalDatasetGenerator(
        n_treatments=3, k=1, seed=17, beta_d=np.array([[0.], [slope], [-slope]]),
        u_strength_d=latent, target_d_rate=[8., 1., 1.],
    )
    frame = generator.generate(n=1000)
    np.testing.assert_allclose(
        frame[["m_d_0", "m_d_1", "m_d_2"]].mean(), [0.8, 0.1, 0.1], rtol=1e-8,
    )


def test_calibration_with_nearly_separated_discrete_groups():
    generator = MultiCausalDatasetGenerator(
        n_treatments=3, k=1, seed=17, target_d_rate=[0.01, 0.70, 0.29],
        confounder_specs=[{"name": "flag", "dist": "bernoulli", "p": 0.5}],
        beta_d=np.array([[0.], [1000.], [-1000.]]),
    )
    frame = generator.generate(n=1000)
    np.testing.assert_allclose(
        frame[["m_d_0", "m_d_1", "m_d_2"]].mean(), [0.01, 0.70, 0.29], rtol=1e-8,
    )


@pytest.mark.parametrize("bad_weight", [0., -1., np.nan, np.inf])
def test_calibration_rejects_invalid_weights(bad_weight):
    generator = MultiCausalDatasetGenerator(target_d_rate=[1., 1., bad_weight])
    with pytest.raises(ValueError, match="finite, strictly positive"):
        generator.generate(n=10)


def test_multicausal_tau_is_additive_with_theta():
    n = 2000

    def tau_t1(x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], 0.10, dtype=float)

    def tau_t2(x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], -0.05, dtype=float)

    gen = MultiCausalDatasetGenerator(
        n_treatments=3,
        k=2,
        beta_y=np.array([0.0, 0.0], dtype=float),
        beta_d=np.zeros((3, 2), dtype=float),
        theta=[0.0, 0.25, -0.10],
        tau=[None, tau_t1, tau_t2],
        outcome_type="continuous",
        sigma_y=1.0,
        include_oracle=True,
        seed=123,
    )

    df = gen.generate(n)

    assert np.max(np.abs(df["tau_link_d_1"].to_numpy(dtype=float) - 0.35)) < 1e-12
    assert np.max(np.abs(df["tau_link_d_2"].to_numpy(dtype=float) - (-0.15))) < 1e-12


def test_multicausal_scalar_u_strength_d_changes_m_obs_vs_m():
    n = 4000

    gen_conf = MultiCausalDatasetGenerator(
        n_treatments=3,
        k=2,
        beta_y=np.array([0.0, 0.0], dtype=float),
        beta_d=np.zeros((3, 2), dtype=float),
        alpha_d=[0.0, 0.0, 0.0],
        u_strength_d=1.0,  # scalar now maps to [0, c, c]
        outcome_type="continuous",
        include_oracle=True,
        seed=77,
    )
    df_conf = gen_conf.generate(n)

    diff_t0 = np.mean(np.abs(df_conf["m_d_0"].to_numpy(dtype=float) - df_conf["m_obs_d_0"].to_numpy(dtype=float)))
    assert float(diff_t0) > 1e-3
    assert float(np.std(df_conf["m_obs_d_0"].to_numpy(dtype=float))) > 1e-3

    gen_no_conf = MultiCausalDatasetGenerator(
        n_treatments=3,
        k=2,
        beta_y=np.array([0.0, 0.0], dtype=float),
        beta_d=np.zeros((3, 2), dtype=float),
        alpha_d=[0.0, 0.0, 0.0],
        u_strength_d=0.0,
        outcome_type="continuous",
        include_oracle=True,
        seed=77,
    )
    df_no_conf = gen_no_conf.generate(n)

    diff_t0_no_conf = np.mean(
        np.abs(df_no_conf["m_d_0"].to_numpy(dtype=float) - df_no_conf["m_obs_d_0"].to_numpy(dtype=float))
    )
    assert float(diff_t0_no_conf) < 1e-12
