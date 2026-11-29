import numpy as np
import pytest
from scipy.special import logit

from causalis.dgp import CausalDatasetGenerator


def test_poisson_overflow_guard_clips_link_scale():
    # Extremely large alpha_y would overflow exp without clipping
    gen = CausalDatasetGenerator(outcome_type="poisson", alpha_y=1000.0, k=0, seed=0)
    df = gen.generate(256)

    # y, g0, g1 should be finite and g0/g1 bounded by exp(20)
    assert np.isfinite(df["y"]).all()
    assert np.isfinite(df["g0"]).all()
    assert np.isfinite(df["g1"]).all()
    max_allowed = np.exp(20.0) + 1e-6
    assert float(df["g0"].max()) <= max_allowed
    assert float(df["g1"].max()) <= max_allowed


@pytest.mark.parametrize("strength", [0.0, 2.0])
def test_calibrator_reaches_target_for_large_constant_scores(strength):
    confounder_specs = [{"name": "x", "dist": "normal", "mu": 100.0, "sd": 0.0}]
    target = 0.2
    gen = CausalDatasetGenerator(
        confounder_specs=confounder_specs,
        beta_d=np.array([100.0]),
        target_d_rate=target,
        u_strength_d=strength,
        seed=123,
    )
    df = gen.generate(2000)

    np.testing.assert_allclose(df["m"], target, atol=1e-10)
    assert df["d"].nunique() == 2
    if strength == 0:
        assert gen.alpha_d == pytest.approx(logit(target) - 10_000.0, abs=1e-9)
