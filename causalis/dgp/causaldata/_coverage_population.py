"""Fixed synthetic customer population for observational coverage benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .sampling import _sigmoid

from ._structural import _StructuralGenerator


_FEATURES = (
    "age_years",
    "tenure_months",
    "sessions_last_month",
    "spend_last_month",
    "annual_income",
    "member",
    "mobile_user",
)
_POPULATION_SIZE = 32_768


@lru_cache(maxsize=1)
def _customer_population() -> tuple[pd.DataFrame, np.ndarray]:
    """Construct the reference customer population and model inputs once."""
    rng = np.random.default_rng(37_826)
    n = _POPULATION_SIZE
    age = np.clip(np.rint(rng.normal(42, 14, n)), 18, 79).astype(int)
    age_scaled = (age - 45) / 15

    tenure_center = np.clip(17 + 0.58 * (age - 25), 4, 57)
    tenure = np.clip(np.rint(tenure_center * np.exp(rng.normal(0, 0.73, n))), 1, 144).astype(int)
    tenure_scaled = np.log1p(tenure) - np.log1p(24)

    career_age = age - 40
    income_link = 0.018 * career_age - 0.00054 * career_age**2 + 0.10 * tenure_scaled
    income = np.rint(
        np.clip(52_000 * np.exp(income_link + rng.normal(0, 0.56, n)), 12_000, 250_000)
    )
    income_scaled = np.log(income / 50_000)

    affinity = rng.standard_normal(n)
    member = rng.binomial(
        1, _sigmoid(-0.90 + 0.65 * tenure_scaled + 0.30 * income_scaled + 0.24 * affinity)
    )
    mobile = rng.binomial(1, _sigmoid(1.15 - 0.55 * age_scaled + 0.25 * affinity))

    session_mean = 9.0 * np.exp(0.38 * member + 0.29 * mobile + 0.12 * tenure_scaled + 0.34 * affinity)
    dispersion = 2.4
    sessions = np.minimum(
        rng.negative_binomial(dispersion, dispersion / (dispersion + session_mean)), 120
    )
    sessions_scaled = np.log1p(sessions) - np.log1p(12)

    positive_spend = rng.binomial(
        1, _sigmoid(0.20 + 0.40 * sessions_scaled + 0.45 * member + 0.24 * income_scaled)
    )
    spend_link = 0.27 * sessions_scaled + 0.33 * member + 0.40 * income_scaled
    spend = np.round(
        positive_spend * np.minimum(48.0 * np.exp(spend_link + rng.normal(0, 0.62, n)), 900), 2
    )
    spend_scaled = np.log1p(spend) - np.log1p(45)

    observed = pd.DataFrame(
        dict(zip(_FEATURES, (age, tenure, sessions, spend, income, member, mobile)))
    )
    scaled = np.column_stack(
        (age_scaled, tenure_scaled, sessions_scaled, spend_scaled, income_scaled, member, mobile)
    )
    return observed, scaled


def _draw_customers(
    rng: np.random.Generator, n: int
) -> tuple[pd.DataFrame, np.ndarray]:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 2:
        raise ValueError("n must be an integer of at least 2.")
    observed, scaled = _customer_population()
    indices = rng.integers(len(observed), size=n)
    return observed.iloc[indices].reset_index(drop=True), scaled[indices]


def _population_effects(
    cate: np.ndarray, propensity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average each active arm's CATE over customers, then over its treated population."""
    return cate.mean(axis=0), np.average(cate, axis=0, weights=propensity)


def _simulate_customers(
    n: int,
    seed: int,
    generator_type: Callable[..., _StructuralGenerator],
    columns: list[str],
    **model_parameters: Any,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Draw observed rows and integrate the same model over the fixed population."""
    customer_seed, model_seed = np.random.SeedSequence(seed).spawn(2)
    observed, scaled = _draw_customers(np.random.default_rng(customer_seed), n)
    generator = generator_type(
        k=scaled.shape[1],
        x_sampler=lambda _n, _k, _seed: scaled,
        seed=int(model_seed.generate_state(1, dtype=np.uint64)[0]),
        include_oracle=True,
        **model_parameters,
    )
    simulated = generator.generate(n)
    frame = pd.concat((simulated[columns], observed), axis=1)

    _, population = _customer_population()
    propensity, means = generator._population_oracle(population)
    ate, atte = _population_effects(means[:, 1:] - means[:, :1], propensity[:, 1:])
    return frame, ate, atte
