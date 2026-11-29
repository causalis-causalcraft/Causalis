"""Observational simulation designs with exact population effects for IRM.

Each draw samples customers with replacement from a fixed, fully synthetic
population. The covariates have realistic units and jointly varying customer
attributes. The generators average conditional effects over the entire
reference population to compute ground truth.

Very small draws may lack a treatment arm or covariate variation and fail
``CausalData`` validation or provide too little support to fit IRM.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

from causalis.data_contracts.causaldata import CausalData
from .sampling import _sigmoid

from ._coverage_population import (
    _FEATURES,
    _customer_population,
    _draw_customers,
    _population_effects,
    _simulate_customers,
)
from .base import CausalDatasetGenerator


_ORACLE_COLUMNS = ["m", "g0", "g1", "cate"]


@dataclass(frozen=True)
class IRMCoverageSample:
    """A generated dataset and its population and row-level ground truth.

    ``data`` contains the observed outcome, treatment, pre-treatment covariates
    and, for clustered samples, a cluster identifier. ``oracle`` has the same
    row index and stores the marginal propensity ``m``, the potential-outcome
    means ``g0`` and ``g1``, and their difference ``cate``.

    ``ate`` averages the conditional effect over all reference customers.
    ``atte`` averages it over those customers using propensity weights, which
    integrates over the treatment assignment. Both targets are fixed across
    seeds and sample sizes and are on the observed outcome scale.
    """

    data: CausalData
    oracle: pd.DataFrame
    ate: float
    atte: float


def _generate_iid(n: int, seed: int, **model_parameters: Any) -> IRMCoverageSample:
    frame, ate, atte = _simulate_customers(
        n, seed, CausalDatasetGenerator, ["y", "d", *_ORACLE_COLUMNS], **model_parameters
    )
    return _make_sample(frame, float(ate[0]), float(atte[0]))


def _make_sample(
    frame: pd.DataFrame,
    ate: float,
    atte: float,
    *,
    cluster: str | None = None,
) -> IRMCoverageSample:
    data = CausalData(
        df=frame,
        treatment="d",
        outcome="y",
        confounders=list(_FEATURES),
        cluster=cluster,
    )
    return IRMCoverageSample(
        data=data,
        oracle=frame.loc[data.df.index, _ORACLE_COLUMNS].copy(),
        ate=ate,
        atte=atte,
    )


def generate_irm_linear(n: int = 3_000, seed: int = 42) -> IRMCoverageSample:
    """Generate an additive Gaussian outcome with a constant effect of 1.25.

    Measured customer attributes influence logistic treatment assignment and
    the outcome mean. Outcome noise is independent of assignment.
    """
    alpha_d = -0.65
    beta_d = np.array([0.10, 0.18, 0.22, 0.13, 0.12, 0.45, 0.18])
    alpha_y = 4.9
    beta_y = np.array([0.22, 0.18, 0.45, 0.40, 0.15, 0.65, 0.22])
    theta = 1.25
    return _generate_iid(
        n,
        seed,
        outcome_type="continuous",
        alpha_d=alpha_d,
        beta_d=beta_d,
        alpha_y=alpha_y,
        beta_y=beta_y,
        theta=theta,
        sigma_y=1.20,
    )


def generate_irm_binary(n: int = 3_000, seed: int = 42) -> IRMCoverageSample:
    """Generate binary conversion with lower treatment prevalence.

    The conversion risk and the treatment's log-odds effect depend on observed
    customer attributes. Conversion and assignment draws use independent
    innovations, and the oracle effect is a risk difference.
    """
    alpha_d = -1.50
    beta_d = np.array([-0.06, 0.12, 0.18, 0.09, 0.15, 0.42, 0.14])
    alpha_y = -1.68
    beta_y = np.array([-0.10, 0.17, 0.25, 0.08, 0.12, 0.36, 0.18])
    effect_intercept = 0.32
    effect_slopes = np.array([0.02, -0.045, 0.18, 0.05, 0.05, 0.44, 0.10])
    return _generate_iid(
        n,
        seed,
        outcome_type="binary",
        alpha_d=alpha_d,
        beta_d=beta_d,
        alpha_y=alpha_y,
        beta_y=beta_y,
        tau=lambda x: effect_intercept + x @ effect_slopes,
    )


def generate_irm_two_part(n: int = 3_000, seed: int = 42) -> IRMCoverageSample:
    """Generate purchase spending with a point mass at zero and a Gamma tail.

    Treatment can shift both purchase probability and mean spending among
    buyers. The positive-amount mean is total expected spend divided by the
    probability of purchase. This produces skewed individual outcomes with
    an additive conditional mean and a heterogeneous effect of treatment.
    """
    alpha_d = -0.58
    beta_d = np.array([0.06, 0.12, 0.20, 0.20, 0.18, 0.55, 0.10])
    baseline_spend = 38.0
    baseline_slopes = np.array([-0.75, 1.80, 3.00, 3.20, 2.30, 6.00, 0.80])
    effect_intercept = 5.8
    effect_slopes = np.array([0.25, 0.30, 1.10, 1.70, 1.80, 5.80, 0.85])
    alpha_purchase = -0.10
    beta_purchase = np.array([-0.08, 0.11, 0.20, 0.19, 0.09, 0.47, 0.08])
    purchase_shift = 0.23
    purchase_shift_slopes = np.array([0.02, 0.03, 0.04, 0.07, 0.04, 0.09, 0.08])

    def control_log_mean(x: np.ndarray) -> np.ndarray:
        purchase_risk = _sigmoid(alpha_purchase + x @ beta_purchase)
        return np.log((baseline_spend + x @ baseline_slopes) / purchase_risk)

    def treatment_log_mean_shift(x: np.ndarray) -> np.ndarray:
        purchase_risk = _sigmoid(
            alpha_purchase + purchase_shift + x @ (beta_purchase + purchase_shift_slopes)
        )
        treated_mean = baseline_spend + effect_intercept + x @ (baseline_slopes + effect_slopes)
        return np.log(treated_mean / purchase_risk) - control_log_mean(x)

    return _generate_iid(
        n,
        seed,
        outcome_type="tweedie",
        alpha_d=alpha_d,
        beta_d=beta_d,
        g_y=control_log_mean,
        tau=treatment_log_mean_shift,
        alpha_zi=alpha_purchase,
        beta_zi=beta_purchase,
        tau_zi=lambda x: purchase_shift + x @ purchase_shift_slopes,
        pos_dist="gamma",
        gamma_shape=3.0,
    )


def generate_irm_clustered(
    n: int = 3_000, seed: int = 42, *, n_clusters: int | None = None
) -> IRMCoverageSample:
    """Generate a continuous outcome for independent markets of varying sizes.

    Unequal market sizes are drawn independently of customer attributes and
    assignment and outcome innovations. Market and individual Gaussian
    assignment shocks form a copula with unit-variance marginals, preserving
    the marginal logistic propensity. A separate market shock enters both
    potential outcomes. This induces within-market dependence while retaining
    conditional unconfoundedness and customer-weighted population effects.
    """
    size_seed, customer_seed, assignment_seed, outcome_seed = np.random.SeedSequence(seed).spawn(4)
    observed, x = _draw_customers(np.random.default_rng(customer_seed), n)
    if n_clusters is None:
        n_clusters = max(2, min(100, n // 20))
    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, Integral)
        or not 2 <= n_clusters <= n
    ):
        raise ValueError("n_clusters must be an integer between 2 and n.")

    size_rng = np.random.default_rng(size_seed)
    market_weights = size_rng.lognormal(mean=0.0, sigma=0.67, size=n_clusters)
    minimum_size = max(1, n // (5 * n_clusters))
    market_sizes = minimum_size + size_rng.multinomial(
        n - minimum_size * n_clusters, market_weights / market_weights.sum()
    )
    cluster = np.repeat(np.arange(n_clusters), market_sizes)

    alpha_d = -0.45
    beta_d = np.array([0.06, 0.14, 0.27, 0.15, 0.15, 0.50, 0.13])
    alpha_y = 5.0
    beta_y = np.array([0.20, 0.25, 0.43, 0.36, 0.24, 0.70, 0.15])
    effect_intercept = 1.35
    effect_slopes = np.array([0.05, 0.38, 1.00, 0.65, 0.45, 1.40, 0.20])

    def market_oracle(covariates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            _sigmoid(alpha_d + covariates @ beta_d),
            alpha_y + covariates @ beta_y,
            effect_intercept + covariates @ effect_slopes,
        )

    propensity, g0, cate = market_oracle(x)
    assignment_rng = np.random.default_rng(assignment_seed)
    assignment_correlation = 0.55
    assignment_market_shock = assignment_rng.standard_normal(n_clusters)[cluster]
    assignment_individual_shock = assignment_rng.standard_normal(n)
    assignment_shock = (
        np.sqrt(assignment_correlation) * assignment_market_shock
        + np.sqrt(1.0 - assignment_correlation) * assignment_individual_shock
    )
    treatment = ndtr(assignment_shock) < propensity
    outcome_rng = np.random.default_rng(outcome_seed)
    outcome = (
        outcome_rng.normal(g0 + treatment * cate, 0.85)
        + outcome_rng.normal(0, 0.80, n_clusters)[cluster]
    )
    g1 = g0 + cate
    frame = observed.assign(
        y=outcome, d=treatment, cluster=cluster, m=propensity, g0=g0, g1=g1, cate=g1 - g0
    )
    _, population = _customer_population()
    population_propensity, _, population_cate = market_oracle(population)
    ate, atte = _population_effects(population_cate[:, None], population_propensity[:, None])
    return _make_sample(frame, float(ate[0]), float(atte[0]), cluster="cluster")


__all__ = [
    "IRMCoverageSample",
    "generate_irm_linear",
    "generate_irm_binary",
    "generate_irm_two_part",
    "generate_irm_clustered",
]
