import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from causalis.dgp import CausalDatasetGenerator


def test_target_rate_matches_the_marginal_propensity_for_every_latent_draw():
    target = 0.3
    g = CausalDatasetGenerator(k=0, u_strength_d=2.0, target_d_rate=target, seed=7)
    left = g.generate(20, U=np.full(20, -1.0))
    right = g.generate(20, U=np.full(20, 1.0))

    reference, _ = quad(
        lambda u: expit(g.alpha_d + 2.0 * u) * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi),
        -12, 12,
    )
    assert reference == pytest.approx(target, abs=1e-10)
    np.testing.assert_allclose(left["m"], reference, atol=1e-10)
    np.testing.assert_array_equal(left["m"], right["m"])
    assert (left["m_obs"] < target).all()
    assert (right["m_obs"] > target).all()


@pytest.mark.parametrize("target", [0.0, 1.0, -0.1, 1.1, np.nan])
def test_invalid_treatment_rates_are_rejected(target):
    with pytest.raises(ValueError, match="target_d_rate"):
        CausalDatasetGenerator(target_d_rate=target).generate(10)
