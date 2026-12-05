"""Observational simulation designs with exact multi-arm population effects.

Each dataset draws customers with replacement from the fixed synthetic
customer population used by the binary-treatment coverage designs. Assignment
depends on measured customer attributes through a multinomial logistic model.
The outcome uses a separate innovation, so treatment is unconfounded given
the observed covariates. Very small draws may lack support for an arm or
feature and fail ``CausalData`` validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causalis.data_contracts.causaldata import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData as MultiCausalData
from ._coverage_population import _FEATURES, _simulate_customers
from .multi_base import MultiCausalDatasetGenerator


@dataclass(frozen=True)
class MultiIRMCoverageSample:
    """Observed data and exact population and row-level effects.

    ``data`` contains the outcome, one-hot treatment columns, and measured
    confounders. ``oracle`` has the same row index and contains the propensity
    ``m_<arm>`` and potential-outcome mean ``g_<arm>`` for each arm, plus the
    difference ``cate_<arm>`` from control for each active arm.

    ``ate`` and ``atte`` are indexed by active arm name. For an arm, ATE is
    the mean of its conditional effect over all reference customers. ATTE
    averages that effect with weights proportional to that arm's propensity,
    integrating over assignment to that particular arm. Both targets are on
    the observed outcome scale and fixed across seeds and sample sizes.
    """

    data: CausalData
    oracle: pd.DataFrame
    ate: pd.Series
    atte: pd.Series


def _generate_sample(
    n: int,
    seed: int,
    arms: tuple[str, ...],
    *,
    outcome_type: str,
    alpha_d: np.ndarray,
    beta_d: np.ndarray,
    alpha_y: float,
    beta_y: np.ndarray,
    theta: np.ndarray,
    effect_slopes: np.ndarray,
    sigma_y: float = 1.0,
    gamma_shape: float = 2.0,
) -> MultiIRMCoverageSample:
    active = arms[1:]
    oracle_columns = [
        *(f"m_{arm}" for arm in arms),
        *(f"g_{arm}" for arm in arms),
        *(f"cate_{arm}" for arm in active),
    ]

    frame, ate, atte = _simulate_customers(
        n,
        seed,
        MultiCausalDatasetGenerator,
        ["y", *arms, *oracle_columns],
        n_treatments=len(arms),
        d_names=list(arms),
        outcome_type=outcome_type,
        alpha_d=alpha_d,
        beta_d=beta_d,
        alpha_y=alpha_y,
        beta_y=beta_y,
        theta=theta,
        tau=[lambda x, slopes=slopes: x @ slopes for slopes in effect_slopes],
        sigma_y=sigma_y,
        gamma_shape=gamma_shape,
    )
    data = CausalData(
        df=frame,
        outcome="y",
        treatment_names=list(arms),
        confounders=list(_FEATURES),
        control_treatment=arms[0],
    )
    return MultiIRMCoverageSample(
        data=data,
        oracle=frame[oracle_columns],
        ate=pd.Series(ate, index=active, name="ATE"),
        atte=pd.Series(atte, index=active, name="ATTE"),
    )


def generate_multi_irm_linear(n: int = 3_000, seed: int = 42) -> MultiIRMCoverageSample:
    """Generate a continuous engagement index under three service offerings.

    Digital guidance is more likely for mobile and active users. Concierge
    support reaches more established customers. Each service changes the
    Gaussian outcome's conditional mean in a different way.
    """
    return _generate_sample(
        n,
        seed,
        ("standard_service", "digital_guidance", "concierge_support"),
        outcome_type="continuous",
        alpha_d=np.array([-0.35, -0.85]),
        beta_d=np.array(
            [
                [-0.10, 0.12, 0.27, 0.08, 0.03, 0.24, 0.48],
                [0.16, 0.18, 0.02, 0.15, 0.22, 0.40, -0.12],
            ]
        ),
        alpha_y=5.5,
        beta_y=np.array([0.20, 0.23, 0.48, 0.38, 0.18, 0.60, 0.29]),
        theta=np.array([0.75, 1.20]),
        effect_slopes=np.array(
            [
                [-0.10, 0.04, 0.50, 0.12, 0.02, 0.21, 0.22],
                [0.10, 0.24, -0.52, 0.04, 0.08, 0.60, -0.15],
            ]
        ),
        sigma_y=1.10,
    )


def generate_multi_irm_binary(n: int = 3_000, seed: int = 42) -> MultiIRMCoverageSample:
    """Generate a renewal indicator under four offers.

    The renewal reminder has zero effect, despite selective receipt. The
    loyalty discount and annual plan offer have heterogeneous risk
    differences that depend on customer attributes.
    """
    return _generate_sample(
        n,
        seed,
        (
            "standard_renewal",
            "renewal_reminder",
            "loyalty_discount",
            "annual_plan_offer",
        ),
        outcome_type="binary",
        alpha_d=np.array([-0.45, -0.96, -1.37]),
        beta_d=np.array(
            [
                [-0.08, -0.09, 0.14, 0.11, 0.05, 0.13, 0.46],
                [0.05, 0.16, 0.09, 0.18, 0.12, 0.35, 0.05],
                [0.12, 0.27, -0.11, -0.06, 0.22, 0.32, -0.08],
            ]
        ),
        alpha_y=-0.85,
        beta_y=np.array([0.10, 0.19, 0.23, 0.09, 0.14, 0.42, 0.17]),
        theta=np.array([0.0, 0.58, -0.15]),
        effect_slopes=np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-0.04, 0.08, 0.17, 0.04, -0.08, 0.26, 0.05],
                [0.10, 0.18, -0.05, 0.06, 0.20, 0.18, -0.05],
            ]
        ),
    )


def generate_multi_irm_count(n: int = 3_000, seed: int = 42) -> MultiIRMCoverageSample:
    """Generate Poisson contact counts under three support options.

    The mean number of follow-up contacts depends on the customer's observed
    usage and service history. Self-service guidance and callback offers can
    reduce repeat contacts, with different effects across customers.
    """
    return _generate_sample(
        n,
        seed,
        ("standard_support", "self_service_guide", "callback_offer"),
        outcome_type="poisson",
        alpha_d=np.array([-0.39, -0.94]),
        beta_d=np.array(
            [
                [-0.10, -0.02, 0.34, 0.08, -0.03, -0.04, 0.50],
                [0.17, 0.20, 0.10, 0.12, 0.14, 0.38, -0.10],
            ]
        ),
        alpha_y=np.log(2.6),
        beta_y=np.array([0.10, -0.12, 0.25, 0.06, -0.07, -0.15, 0.07]),
        theta=np.array([-0.30, -0.14]),
        effect_slopes=np.array(
            [
                [0.03, -0.02, -0.09, -0.01, 0.02, 0.13, -0.15],
                [-0.11, -0.06, 0.08, -0.02, 0.05, -0.18, 0.02],
            ]
        ),
    )


def generate_multi_irm_gamma(n: int = 3_000, seed: int = 42) -> MultiIRMCoverageSample:
    """Generate positive, right-skewed claim handling costs for four processes.

    Prior usage, spending, and other customer attributes affect rollout into
    the processes and expected cost. The least common arm is priority
    processing, which generally increases cost relative to standard review.
    """
    return _generate_sample(
        n,
        seed,
        (
            "standard_claim_review",
            "digital_claim_review",
            "adjuster_callback",
            "priority_processing",
        ),
        outcome_type="gamma",
        alpha_d=np.array([-0.38, -0.78, -1.12]),
        beta_d=np.array(
            [
                [-0.11, -0.05, 0.22, 0.07, 0.08, -0.04, 0.38],
                [0.11, 0.17, 0.13, 0.08, 0.10, 0.34, -0.14],
                [0.04, 0.13, 0.16, 0.20, 0.17, 0.33, 0.09],
            ]
        ),
        alpha_y=np.log(88),
        beta_y=np.array([0.10, 0.12, 0.19, 0.15, 0.12, 0.22, 0.02]),
        theta=np.array([-0.20, -0.12, 0.32]),
        effect_slopes=np.array(
            [
                [0.05, 0.04, -0.08, -0.02, -0.01, 0.06, -0.12],
                [-0.07, -0.05, 0.11, 0.05, 0.04, -0.18, 0.04],
                [-0.01, 0.06, 0.09, 0.07, 0.11, 0.13, 0.04],
            ]
        ),
        gamma_shape=2.5,
    )


__all__ = [
    "MultiIRMCoverageSample",
    "generate_multi_irm_linear",
    "generate_multi_irm_binary",
    "generate_multi_irm_count",
    "generate_multi_irm_gamma",
]
