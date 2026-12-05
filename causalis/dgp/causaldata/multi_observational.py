"""Gamma and binary simulation designs for multi-treatment IRM."""

from __future__ import annotations

from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData as MultiCausalData
from .sampling import _deterministic_ids

from .multi_functional import generate_multitreatment


# Shared defaults across the 26 multi-treatment scenarios.
_D_NAMES = ["d_0", "d_1", "d_2"]
_TARGET_D_RATE = [0.5, 0.25, 0.25]
_COPULA_RHO = 0.30


def _toeplitz_copula_corr(n_features: int, rho: float = _COPULA_RHO) -> np.ndarray:
    # Positive-definite Toeplitz structure: nearby features are more correlated.
    idx = np.arange(n_features)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _run_multitreatment_26(
    *,
    n: int,
    seed: int,
    include_oracle: bool,
    return_causal_data: bool,
    outcome_type: str,
    confounder_specs: List[dict],
    beta_y: np.ndarray,
    beta_d: np.ndarray,
    theta: List[float],
    tau: List[Optional[Callable[[np.ndarray], np.ndarray]]],
    alpha_y: float = 0.0,
    gamma_shape: float = 2.0,
) -> Union[pd.DataFrame, CausalData]:
    # Centralized wrapper so binary/gamma variants share calibration + naming conventions.
    return generate_multitreatment(
        n=n,
        n_treatments=3,
        outcome_type=outcome_type,
        alpha_y=alpha_y,
        gamma_shape=gamma_shape,
        tau=tau,
        target_d_rate=_TARGET_D_RATE,
        confounder_specs=confounder_specs,
        use_copula=True,
        copula_corr=_toeplitz_copula_corr(len(confounder_specs)),
        beta_y=beta_y,
        beta_d=beta_d,
        theta=theta,
        random_state=seed,
        include_oracle=include_oracle,
        return_causal_data=return_causal_data,
        d_names=_D_NAMES,
    )


def generate_multitreatment_gamma_26(
    n: int = 100_000,
    seed: int = 42,
    include_oracle: bool = False,
    return_causal_data: bool = True,
) -> Union[pd.DataFrame, CausalData]:
    r"""
    Pre-configured multi-treatment dataset with Gamma-distributed outcome.

    - 3 treatment classes: ``d_0`` (control), ``d_1``, ``d_2``
    - 8 confounders with realistic marginals sampled through a Gaussian copula
    - Gamma outcome with log-link confounding and heterogeneous arm effects
    - Stable, unique ``user_id`` values, registered in ``CausalData`` when returned

    Examples
    --------
    >>> df = generate_multitreatment_gamma_26(n=256, seed=7, return_causal_data=False)
    >>> bool(df[["d_0", "d_1", "d_2"]].sum(axis=1).eq(1).all())
    True
    >>> {"tenure_months", "credit_utilization", "y"}.issubset(df.columns)
    True

    Notes
    -----
    Let
    :math:`X = (\text{tenure}, \text{sessions}, \text{spend}, \text{premium}, \text{urban}, \text{tickets}, \text{discount}, \text{credit})`
    denote the 8 observed confounders. The treatment assignment mechanism is a
    multinomial logit with calibrated marginal arm rates near
    :math:`(0.50, 0.25, 0.25)`:

    .. math::

        s_k(X) = \alpha_{d,k} + \beta_{d,k}^{\top} X, \qquad
        \Pr(D = k \mid X) = \frac{\exp(s_k(X))}{\sum_{j=0}^{2} \exp(s_j(X))}.

    The Gaussian copula uses latent normal scores :math:`Z` with Toeplitz
    correlation :math:`\mathrm{Corr}(Z_i, Z_j) = 0.3^{|i-j|}`. Each
    confounder is obtained by transforming its score to its specified marginal.

    The outcome uses a log link. For arm :math:`k`,

    .. math::

        \log \mu_k(X) = \alpha_y + \beta_y^{\top} X + \theta_k + \tau_k(X),
        \qquad
        Y(k) \mid X \sim \Gamma(\text{shape}=2, \text{scale}=\mu_k(X)/2).

    This scenario fixes :math:`\theta = (0, -0.05, 0.10)` and uses the
    heterogeneous shifts

    .. math::

        \tau_1(X) =
        \min \left\{
        -0.22
        - 0.0010 \, \text{tenure}
        - 0.006 \, \text{sessions}
        - 0.05 \, \text{premium}
        - 0.04 \, \text{discount}
        - 0.10 \, (\text{credit} - 0.45),
        -0.02
        \right\},

    .. math::

        \tau_2(X) =
        \max \left\{
        0.16
        + 0.014 \, \text{sessions}
        + 0.030 \, \log(1 + \text{spend})
        + 0.06 \, \text{urban}
        - 0.006 \, \text{tickets}
        + 0.12 \, (\text{credit} - 0.45),
        0.02
        \right\}.

    So ``d_1`` is always weakly worse than control on the log-mean scale, while
    ``d_2`` is always weakly better than control.
    """
    confounder_specs = [
        {"name": "tenure_months",     "dist": "normal",   "mu": 24, "sd": 12, "clip_min": 0, "clip_max": 120},
        {"name": "avg_sessions_week", "dist": "normal",   "mu": 5,  "sd": 2,  "clip_min": 0, "clip_max": 40},
        {"name": "spend_last_month",  "dist": "lognormal","mu": np.log(60), "sigma": 0.9, "clip_max": 500},
        {"name": "premium_user",      "dist": "bernoulli","p": 0.25},
        {"name": "urban_resident",    "dist": "bernoulli","p": 0.60},
        {"name": "support_tickets_q", "dist": "poisson",  "lam": 1.5, "clip_max": 15},
        {"name": "discount_eligible", "dist": "bernoulli","p": 0.35},
        {"name": "credit_utilization","dist": "beta",     "mean": 0.45, "kappa": 20.0},
    ]

    beta_y = np.array([0.01, 0.08, 0.0015, 0.35, 0.12, 0.06, 0.20, 0.50], dtype=float)

    beta_d = np.array([
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.01, 0.10, 0.0015, 0.50, 0.20, 0.05, 0.35, 0.40],
        # Align d_2 selection with positive-effect drivers so oracle ATTE exceeds ATE.
        [-0.008, 0.13, 0.0020, 0.10, 0.30, -0.08, 0.00, 0.55],
    ], dtype=float)

    theta = [0.0, -0.05, 0.10]

    def tau_d1(x: np.ndarray) -> np.ndarray:
        # Columns: 0=tenure, 1=sessions, 3=premium, 6=discount, 7=credit_utilization.
        tenure = np.clip(x[:, 0], 0.0, 120.0)
        sessions = np.clip(x[:, 1], 0.0, 40.0)
        premium = x[:, 3]
        discount = x[:, 6]
        credit = np.clip(x[:, 7], 0.0, 1.0)
        raw = -0.22 - 0.0010 * tenure - 0.006 * sessions - 0.05 * premium - 0.04 * discount - 0.10 * (credit - 0.45)
        # Enforce d_1 < d_0 on the link scale for all rows.
        return np.minimum(raw, -0.02)

    def tau_d2(x: np.ndarray) -> np.ndarray:
        # Columns: 1=sessions, 2=spend_last_month, 4=urban, 5=tickets, 7=credit_utilization.
        sessions = np.clip(x[:, 1], 0.0, 40.0)
        spend = np.log1p(np.clip(x[:, 2], 0.0, 500.0))
        urban = x[:, 4]
        tickets = np.clip(x[:, 5], 0.0, 15.0)
        credit = np.clip(x[:, 7], 0.0, 1.0)
        raw = 0.16 + 0.014 * sessions + 0.030 * spend + 0.06 * urban - 0.006 * tickets + 0.12 * (credit - 0.45)
        # Enforce d_2 > d_0 on the link scale for all rows.
        return np.maximum(raw, 0.02)

    tau = [None, tau_d1, tau_d2]

    df = _run_multitreatment_26(
        n=n,
        outcome_type="gamma",
        confounder_specs=confounder_specs,
        beta_y=beta_y,
        beta_d=beta_d,
        theta=theta,
        tau=tau,
        alpha_y=0.0,
        gamma_shape=2.0,
        seed=seed,
        include_oracle=include_oracle and not return_causal_data,
        return_causal_data=False,
    )
    df.insert(0, "user_id", _deterministic_ids(np.random.default_rng(seed), len(df)))

    if not return_causal_data:
        return df

    return CausalData(
        df=df,
        outcome="y",
        treatment_names=_D_NAMES,
        confounders=[spec["name"] for spec in confounder_specs],
        control_treatment=_D_NAMES[0],
        user_id="user_id",
    )


def generate_multitreatment_binary_26(
    n: int = 100_000,
    seed: int = 42,
    include_oracle: bool = False,
    return_causal_data: bool = True,
) -> Union[pd.DataFrame, CausalData]:
    r"""
    Pre-configured multi-treatment dataset with Binary outcome.

    - 3 treatment classes: ``d_0`` (control), ``d_1``, ``d_2``
    - 8 confounders with realistic marginals sampled through a Gaussian copula
    - Binary outcome with a logistic baseline and heterogeneous arm effects

    Examples
    --------
    >>> df = generate_multitreatment_binary_26(n=256, seed=7, return_causal_data=False)
    >>> bool(df[["d_0", "d_1", "d_2"]].sum(axis=1).eq(1).all())
    True
    >>> {"weekly_active_days", "engagement_score", "y"}.issubset(df.columns)
    True

    Notes
    -----
    Let
    :math:`X = (\text{tenure}, \text{active days}, \text{income}, \text{premium}, \text{family}, \text{complaints}, \text{discount}, \text{engagement})`
    denote the 8 confounders. Treatment assignment again follows a calibrated
    multinomial logit with target arm rates near :math:`(0.50, 0.25, 0.25)`:

    .. math::

        s_k(X) = \alpha_{d,k} + \beta_{d,k}^{\top} X, \qquad
        \Pr(D = k \mid X) = \frac{\exp(s_k(X))}{\sum_{j=0}^{2} \exp(s_j(X))}.

    The outcome uses a logistic link with ``alpha_y = -1.1``:

    .. math::

        \operatorname{logit}\Pr(Y(k)=1 \mid X)
        = -1.1 + \beta_y^{\top} X + \theta_k + \tau_k(X).

    This scenario fixes :math:`\theta = (0, -0.18, 0.26)` and uses

    .. math::

        \tau_1(X) =
        \min \left\{
        -0.16
        - 0.0008 \, \text{tenure}
        - 0.020 \, \text{active days}
        - 0.08 \, \text{premium}
        - 0.03 \, \text{complaints}
        - 0.10 \, (\text{engagement} - 0.60),
        -0.02
        \right\},

    .. math::

        \tau_2(X) =
        \max \left\{
        0.14
        + 0.020 \, \text{active days}
        + 0.028 \, \log(1 + \text{income})
        + 0.05 \, \text{family}
        - 0.010 \, \text{complaints}
        + 0.12 \, (\text{engagement} - 0.60),
        0.02
        \right\}.

    The clipping keeps ``d_1`` uniformly below control and ``d_2`` uniformly
    above control on the log-odds scale. The Gaussian copula induces
    dependence through latent normal scores with
    :math:`\mathrm{Corr}(Z_i, Z_j) = 0.3^{|i-j|}`.
    """
    confounder_specs = [
        {"name": "tenure_months",      "dist": "normal",   "mu": 24, "sd": 12, "clip_min": 0, "clip_max": 120},
        {"name": "weekly_active_days", "dist": "normal",   "mu": 4.0, "sd": 1.5, "clip_min": 0, "clip_max": 7},
        {"name": "annual_income_k",    "dist": "gamma",    "shape": 4.0, "scale": 18.0, "clip_max": 300},
        {"name": "premium_user",       "dist": "bernoulli","p": 0.22},
        {"name": "family_plan",        "dist": "bernoulli","p": 0.38},
        {"name": "recent_complaints",  "dist": "poisson",  "lam": 0.8, "clip_max": 10},
        {"name": "discount_eligible",  "dist": "bernoulli","p": 0.30},
        {"name": "engagement_score",   "dist": "beta",     "mean": 0.60, "kappa": 16.0},
    ]

    beta_y = np.array([0.003, 0.11, 0.004, 0.40, -0.25, -0.12, 0.20, 0.90], dtype=float)

    beta_d = np.array([
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.01, 0.09, 0.0018, 0.45, 0.20, 0.08, 0.30, 0.28],
        [-0.004, 0.07, 0.0012, 0.30, 0.12, 0.10, 0.18, 0.22],
    ], dtype=float)

    theta = [0.0, -0.18, 0.26]

    def tau_d1(x: np.ndarray) -> np.ndarray:
        # Columns: 0=tenure, 1=weekly_active_days, 3=premium, 5=complaints, 7=engagement.
        tenure = np.clip(x[:, 0], 0.0, 120.0)
        active_days = np.clip(x[:, 1], 0.0, 7.0)
        premium = x[:, 3]
        complaints = np.clip(x[:, 5], 0.0, 10.0)
        engagement = np.clip(x[:, 7], 0.0, 1.0)
        raw = -0.16 - 0.0008 * tenure - 0.020 * active_days - 0.08 * premium - 0.03 * complaints - 0.10 * (engagement - 0.60)
        # Enforce d_1 < d_0 on the link scale for all rows.
        return np.minimum(raw, -0.02)

    def tau_d2(x: np.ndarray) -> np.ndarray:
        # Columns: 1=weekly_active_days, 2=annual_income_k, 4=family_plan, 5=complaints, 7=engagement.
        active_days = np.clip(x[:, 1], 0.0, 7.0)
        income = np.log1p(np.clip(x[:, 2], 0.0, 300.0))
        family_plan = x[:, 4]
        complaints = np.clip(x[:, 5], 0.0, 10.0)
        engagement = np.clip(x[:, 7], 0.0, 1.0)
        raw = 0.14 + 0.020 * active_days + 0.028 * income + 0.05 * family_plan - 0.010 * complaints + 0.12 * (engagement - 0.60)
        # Enforce d_2 > d_0 on the link scale for all rows.
        return np.maximum(raw, 0.02)

    tau = [None, tau_d1, tau_d2]

    return _run_multitreatment_26(
        n=n,
        outcome_type="binary",
        confounder_specs=confounder_specs,
        beta_y=beta_y,
        beta_d=beta_d,
        theta=theta,
        tau=tau,
        # Keep baseline probability away from 0/1 saturation before treatment shifts.
        alpha_y=-1.1,
        seed=seed,
        include_oracle=include_oracle,
        return_causal_data=return_causal_data,
    )


def generate_multitreatment_irm_26(
    n: int = 100_000,
    seed: int = 42,
    include_oracle: bool = False,
    return_causal_data: bool = True,
) -> Union[pd.DataFrame, CausalData]:
    # Backward-compatible alias.
    return generate_multitreatment_gamma_26(
        n=n,
        seed=seed,
        include_oracle=include_oracle,
        return_causal_data=return_causal_data,
    )
