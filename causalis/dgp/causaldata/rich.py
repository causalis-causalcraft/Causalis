"""Rich observational design with heterogeneous treatment effects."""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

from causalis.data_contracts.causaldata import CausalData
from .sampling import _gaussian_copula, _sigmoid

from ._structural import _split_seeds
from .base import CausalDatasetGenerator


def generate_obs_hte_26_rich(
    n: int = 100000,
    seed: int = 42,
    include_oracle: bool = True,
    return_causal_data: bool = True,
    *,
    treatment_intercept: float | None = None,
) -> Union[pd.DataFrame, CausalData]:
    """
    Observational dataset with richer confounding, nonlinear outcome model,
    nonlinear treatment assignment, and heterogeneous treatment effects.
    Adds additional realistic covariates and dependencies to mimic real data.

    Parameters
    ----------
    n : int, default=100000
        Number of samples.
    seed : int, default=42
        Random seed.
    include_oracle : bool, default=True
        Whether to include oracle ground-truth columns like 'cate', 'propensity', etc.
    return_causal_data : bool, default=True
        If True, returns a CausalData object. If False, returns a pandas DataFrame.
    treatment_intercept : float, optional
        Fixed log-odds intercept for treatment assignment. The default
        calibrates the mean propensity to 5% in each draw. A fixed intercept
        keeps the population treatment rule the same across draws. Both modes
        use independent random streams for covariates and assignment/outcomes.

    Returns
    -------
    pandas.DataFrame or CausalData
        Generated rich observational sample, optionally wrapped as
        ``CausalData``.
    """
    if treatment_intercept is not None and not np.isfinite(treatment_intercept):
        raise ValueError("treatment_intercept must be finite.")
    covariate_seed, assignment_seed = _split_seeds(seed)

    # `x_sampler` builds correlated/derived features; specs define output names/order.
    confounder_specs = [
        {"name": "tenure_months",        "dist": "lognormal", "mu": np.log(24), "sigma": 0.6, "clip_max": 120},
        {"name": "avg_sessions_week",    "dist": "negbin",    "mu": 5, "alpha": 0.5, "clip_max": 40},
        {"name": "spend_last_month",     "dist": "lognormal", "mu": np.log(60), "sigma": 0.9, "clip_max": 500},
        {"name": "age_years",            "dist": "normal",    "mu": 36, "sd": 12, "clip_min": 18, "clip_max": 80},
        {"name": "income_monthly",       "dist": "lognormal", "mu": np.log(4000), "sigma": 0.5, "clip_max": 20000},
        {"name": "prior_purchases_12m",  "dist": "poisson",   "lam": 3, "clip_max": 50},
        {"name": "support_tickets_90d",  "dist": "poisson",   "lam": 1.5, "clip_max": 20},
        {"name": "premium_user",         "dist": "bernoulli", "p": 0.25},
        {"name": "mobile_user",          "dist": "bernoulli", "p": 0.65},
        {"name": "urban_resident",       "dist": "bernoulli", "p": 0.60},
        {"name": "referred_user",        "dist": "bernoulli", "p": 0.20},
    ]

    # Reference points for centered/log features used across multiple equations.
    LOG_SESS_REF = np.log1p(5.0)
    LOG_SESS_REF_GD = np.log1p(3.0)
    LOG_SESS_REF_GZI = np.log1p(4.0)
    LOG_SPEND_REF = np.log1p(60.0)
    LOG_SPEND_REF_GZI = np.log1p(50.0)
    LOG_INCOME_REF = np.log1p(4000.0)
    LOG_TICKETS_REF = np.log1p(1.5)
    LOG_TICKETS_REF_GZI = np.log1p(1.0)

    def _split_rich_features(X: np.ndarray) -> dict[str, np.ndarray]:
        """Build transformed feature views reused across rich-model equations."""
        # Centralized rich feature map reused in g_y, g_d, tau, g_zi, tau_zi.
        tenure, sessions, spend, age, income, purchases, tickets, premium, mobile, urban, referred = X.T
        log_sessions = np.log1p(sessions)
        log_spend = np.log1p(spend)
        return {
            "tenure": tenure,
            "age": age,
            "premium": premium,
            "mobile": mobile,
            "urban": urban,
            "referred": referred,
            "log_sessions": log_sessions,
            "log_spend": log_spend,
            "log_income": np.log1p(income),
            "log_purchases": np.log1p(purchases),
            "log_tickets": np.log1p(tickets),
            "sessions_ctr": log_sessions - LOG_SESS_REF,
            "sessions_ctr_gd": log_sessions - LOG_SESS_REF_GD,
            "spend_ctr": log_spend - LOG_SPEND_REF,
        }

    beta_y = np.array([
        0.005,   # tenure_months
        0.00,    # avg_sessions_week (moved to g_y)
        0.00,    # spend_last_month (moved to g_y)
        0.02,    # age_years
        0.00005, # income_monthly
        0.08,    # prior_purchases_12m
        -0.55,   # support_tickets_90d
        1.10,    # premium_user
        0.40,    # mobile_user
        0.60,    # urban_resident
        0.30,    # referred_user
    ], dtype=float)

    def g_y(X: np.ndarray) -> np.ndarray:
        """Evaluate the nonlinear baseline outcome component."""
        f = _split_rich_features(X)

        return (
            1.4 * np.tanh(f["tenure"] / 24.0)
            + 0.6 * f["sessions_ctr"] ** 2
            + 0.25 * f["spend_ctr"] * f["sessions_ctr"]
            + 0.35 * np.tanh((f["log_income"] - LOG_INCOME_REF) / 1.5)
            - 0.45 * f["log_tickets"]
            + 0.20 * f["log_purchases"] * np.tanh(f["tenure"] / 18.0)
            + 0.30 * f["mobile"] * f["sessions_ctr"]
            + 0.25 * f["premium"] * (f["urban"] - 0.5)
            + 0.15 * f["referred"] * np.tanh(f["tenure"] / 12.0 - 1.0)
            - 0.20 * np.tanh((f["age"] - 40.0) / 15.0)
        )

    beta_d = np.array([
        -0.004,  # tenure_months
        0.00,    # avg_sessions_week (moved to g_d)
        0.00,    # spend_last_month (moved to g_d)
        -0.012,  # age_years
        -0.00005,# income_monthly
        -0.04,   # prior_purchases_12m
        0.22,    # support_tickets_90d
        -0.45,   # premium_user
        -0.08,   # mobile_user
        -0.12,   # urban_resident
        0.10,    # referred_user
    ], dtype=float)

    def g_d(X: np.ndarray) -> np.ndarray:
        """Evaluate the nonlinear treatment-assignment component."""
        f = _split_rich_features(X)

        # Selection is tilted toward lower-baseline users so observed treated means can be lower.
        soft_spend = -0.55 * np.tanh(f["spend_ctr"])
        return (
            soft_spend
            - 0.20 * f["sessions_ctr"] * np.tanh(f["tenure"] / 24.0 - 1.0)
            - 0.25 * f["premium"] * (f["urban"] - 0.5)
            - 0.20 * f["mobile"] * np.tanh(f["sessions_ctr_gd"])
            + 0.30 * f["referred"] * (1.0 - np.tanh(f["tenure"] / 36.0))
            + 0.35 * np.tanh(f["log_tickets"] - LOG_TICKETS_REF)
            - 0.25 * np.tanh((f["log_income"] - LOG_INCOME_REF) / 1.3)
            - 0.12 * np.tanh(f["tenure"] / 24.0)
            - 0.10 * np.tanh((f["age"] - 45.0) / 12.0)
        )

    def tau_fn(X: np.ndarray) -> np.ndarray:
        """Evaluate the treatment effect shift for the positive outcome branch."""
        f = _split_rich_features(X)

        # tau is a log-mean shift for the positive-part branch (not natural-scale CATE).
        # Keep this moderate so the resulting ATTE on the natural scale is not extreme.
        tau = (
            0.08
            + 0.08 * np.tanh(f["sessions_ctr"])
            + 0.11 * f["premium"]
            + 0.03 * f["mobile"]
            + 0.03 * f["referred"]
            - 0.07 * np.tanh(f["tenure"] / 48.0)
            - 0.05 * np.tanh((f["age"] - 40.0) / 15.0)
            + 0.03 * f["urban"] * np.tanh(f["spend_ctr"])
            - 0.04 * np.tanh(f["log_tickets"] - LOG_TICKETS_REF)
        )
        return np.clip(tau, 0.005, 0.35)

    def hte_26_rich_x_sampler(n: int, _k: int, _seed: int) -> np.ndarray:
        """Sample correlated rich covariates and derived behavior indicators."""
        rng = np.random.default_rng(covariate_seed)
        # Start from correlated core demographics/usage, then generate derived binaries/counts.
        base_specs = [
            {"name": "tenure_months",     "dist": "lognormal", "mu": np.log(24), "sigma": 0.6, "clip_max": 120},
            {"name": "avg_sessions_week", "dist": "negbin",    "mu": 5, "alpha": 0.5, "clip_max": 40},
            {"name": "spend_last_month",  "dist": "lognormal", "mu": np.log(60), "sigma": 0.9, "clip_max": 500},
            {"name": "age_years",         "dist": "normal",    "mu": 36, "sd": 12, "clip_min": 18, "clip_max": 80},
            {"name": "income_monthly",    "dist": "lognormal", "mu": np.log(4000), "sigma": 0.5, "clip_max": 20000},
            {"name": "urban_resident",    "dist": "bernoulli", "p": 0.60},
        ]
        corr = np.array([
            [1.00, 0.20, 0.20, 0.30, 0.20, 0.00],
            [0.20, 1.00, 0.45, -0.20, 0.30, 0.10],
            [0.20, 0.45, 1.00, -0.10, 0.40, 0.10],
            [0.30, -0.20, -0.10, 1.00, 0.20, -0.10],
            [0.20, 0.30, 0.40, 0.20, 1.00, 0.10],
            [0.00, 0.10, 0.10, -0.10, 0.10, 1.00],
        ])
        X_base, _ = _gaussian_copula(rng, n, base_specs, corr)

        tenure, sessions, spend, age, income, urban = X_base.T

        log_sessions = np.log1p(sessions)
        log_spend = np.log1p(spend)
        log_income = np.log1p(income)

        # Premium/mobile/referred are behavior-linked, not independent Bernoullis.
        logits_p = -5.0 + 0.7 * log_sessions + 0.45 * log_spend + 0.35 * log_income + 0.015 * tenure
        premium = rng.binomial(1, _sigmoid(logits_p)).astype(float)

        logits_m = 1.5 - 0.03 * (age - 35.0) + 0.30 * urban + 0.25 * log_sessions
        mobile = rng.binomial(1, _sigmoid(logits_m)).astype(float)

        logits_r = -1.2 - 0.02 * (tenure - 12.0) + 0.45 * mobile + 0.20 * urban
        referred = rng.binomial(1, _sigmoid(logits_r)).astype(float)

        # Event-intensity counts are generated from clipped Poisson means for stability.
        mean_purchases = 1.0 + 0.55 * log_sessions + 0.45 * log_spend + 0.25 * premium
        purchases = rng.poisson(lam=np.clip(mean_purchases, 0.1, 30.0)).astype(float)

        mean_tickets = 0.6 + 0.25 * log_sessions + 0.30 * (1.0 - premium) + 0.15 * np.tanh((age - 45.0) / 12.0)
        tickets = rng.poisson(lam=np.clip(mean_tickets, 0.05, 10.0)).astype(float)

        purchases = np.clip(purchases, 0, 50)
        tickets = np.clip(tickets, 0, 20)

        return np.column_stack([
            tenure,
            sessions,
            spend,
            age,
            income,
            purchases,
            tickets,
            premium,
            mobile,
            urban,
            referred,
        ])

    def g_zi(X: np.ndarray) -> np.ndarray:
        """Evaluate the zero-inflation baseline logit component."""
        f = _split_rich_features(X)

        # Zero-inflation baseline: logit P(y>0 | X, D=0).
        return (
            0.45 * np.tanh(f["log_sessions"] - LOG_SESS_REF_GZI)
            + 0.25 * np.tanh(f["log_spend"] - LOG_SPEND_REF_GZI)
            + 0.20 * f["log_purchases"]
            - 0.30 * np.tanh(f["log_tickets"] - LOG_TICKETS_REF_GZI)
            + 0.15 * f["premium"]
            + 0.10 * f["mobile"]
        )

    def tau_zi_fn(X: np.ndarray) -> np.ndarray:
        """Evaluate the treatment effect on the zero-inflation logit branch."""
        f = _split_rich_features(X)

        # Effect on the nonzero-probability branch: logit shift when treated.
        return (
            0.03
            + 0.02 * f["premium"]
            + 0.015 * f["referred"]
            - 0.02 * np.tanh(f["tenure"] / 48.0)
        )

    gen = CausalDatasetGenerator(
        outcome_type="tweedie",
        sigma_y=3.8,
        alpha_d=0.0 if treatment_intercept is None else treatment_intercept,
        target_d_rate=0.05 if treatment_intercept is None else None,
        seed=assignment_seed,
        confounder_specs=confounder_specs,
        x_sampler=hte_26_rich_x_sampler,
        score_bounding=2.0,
        # Positive-part mean model (log link).
        beta_y=beta_y,
        beta_d=beta_d,
        g_y=g_y,
        g_d=g_d,
        tau=tau_fn,
        # Zero-inflation model (logit link).
        alpha_zi=-0.8,
        beta_zi=np.array([
            0.00,   # tenure_months
            0.02,   # avg_sessions_week
            0.00,   # spend_last_month
            -0.01,  # age_years
            0.00002,# income_monthly
            0.10,   # prior_purchases_12m
            -0.15,  # support_tickets_90d
            0.30,   # premium_user
            0.20,   # mobile_user
            0.05,   # urban_resident
            0.15,   # referred_user
        ], dtype=float),
        g_zi=g_zi,
        tau_zi=tau_zi_fn,
        pos_dist="gamma",
        gamma_shape=2.2,
        include_oracle=include_oracle,
    )

    df = gen.generate(n)
    df.insert(0, "user_id", np.arange(1, n + 1))

    if not return_causal_data:
        return df

    confounder_names = [s["name"] for s in confounder_specs]
    return CausalData(
        df=df,
        treatment="d",
        outcome="y",
        confounders=confounder_names,
    )
