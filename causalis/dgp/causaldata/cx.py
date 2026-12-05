"""Customer-experience simulation for multi-treatment IRM."""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData as MultiCausalData
from .sampling import _sigmoid

from ._structural import _split_seeds
from .multi_functional import generate_multitreatment


_CX_TREATMENT_NAMES = ["control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg"]
_CX_CONFOUNDER_SPECS = [
    {"name": "age", "dist": "normal"},
    {"name": "risk_latent", "dist": "normal"},
    {"name": "income", "dist": "normal"},
    {"name": "sessions_30d", "dist": "poisson"},
    {"name": "clicks_7d", "dist": "poisson"},
    {"name": "n_products", "dist": "poisson"},
    {"name": "has_debt", "dist": "bernoulli"},
    {"name": "csat_prev", "dist": "normal"},
    {"name": "prev_contact", "dist": "bernoulli"},
    {"name": "prev_repeat", "dist": "bernoulli"},
    {"name": "prev_apps", "dist": "bernoulli"},
    {"name": "prev_util", "dist": "bernoulli"},
    {"name": "product_emb_1", "dist": "normal"},
    {"name": "product_emb_2", "dist": "uniform"},
    {"name": "channel_callcenter", "dist": "bernoulli"},
    {"name": "channel_partner", "dist": "bernoulli"},
    {"name": "channel_web", "dist": "bernoulli"},
    {"name": "region_B", "dist": "bernoulli"},
    {"name": "region_C", "dist": "bernoulli"},
    {"name": "region_D", "dist": "bernoulli"},
]
_CX_COL = {spec["name"]: idx for idx, spec in enumerate(_CX_CONFOUNDER_SPECS)}
_CX_P_PREV_CONTACT = 0.25
_CX_P_PREV_REPEAT = 0.18
_CX_P_LONG_T2D = 0.22
_CX_P_PREV_APPS = 0.30
_CX_P_PREV_UTIL = 0.28


def _sample_multi_dml_cx_26_x(n: int, _k: int, seed: int) -> np.ndarray:
    """
    Sample the notebook-style CX confounders used by ``generate_multi_dml_cx_26``.

    The source notebook builds contact/repeat propensities from a latent risk
    factor plus channel/region effects, then one-hot encodes the categorical
    features. We reproduce that observed covariate space here so the scenario
    can be generated through the shared multi-treatment DGP engine.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(37.0, 11.0, n), 18.0, 70.0).round()
    age_centered = (age - 37.0) / 10.0

    channels = rng.choice(["web", "app", "partner", "callcenter"], size=n, p=[0.40, 0.35, 0.15, 0.10])
    regions = rng.choice(["A", "B", "C", "D"], size=n, p=[0.35, 0.30, 0.20, 0.15])

    risk = rng.normal(0.0, 1.0, n)
    prev_contact = rng.binomial(1, _CX_P_PREV_CONTACT, n).astype(float)
    prev_repeat = rng.binomial(1, _CX_P_PREV_REPEAT, n).astype(float)

    prev_apps_logit = np.log(_CX_P_PREV_APPS / (1.0 - _CX_P_PREV_APPS)) + 0.7 * risk + 0.15 * age_centered
    prev_apps = rng.binomial(1, _sigmoid(prev_apps_logit), n).astype(float)

    prev_util_logit = np.log(_CX_P_PREV_UTIL / (1.0 - _CX_P_PREV_UTIL)) + 1.1 * prev_apps + 0.6 * risk
    prev_util = rng.binomial(1, _sigmoid(prev_util_logit), n).astype(float)

    sessions_30d = rng.poisson(lam=8.0 + 2.0 * _sigmoid(risk) + 1.2 * prev_apps, size=n).astype(float)
    clicks_7d = rng.poisson(lam=12.0 + 3.0 * _sigmoid(risk) + 0.8 * prev_apps, size=n).astype(float)
    income = np.clip(rng.normal(85_000.0, 30_000.0, n) + 8_000.0 * risk, 25_000.0, 250_000.0)

    p_long = _sigmoid(np.log(_CX_P_LONG_T2D / (1.0 - _CX_P_LONG_T2D)) + 0.10 * (sessions_30d - 8.0) / 5.0)

    n_products = np.clip(rng.poisson(1.6 + 0.3 * _sigmoid(risk) + 0.4 * prev_util, size=n), 0, 8).astype(float)
    has_debt = rng.binomial(1, _sigmoid(-1.0 + 0.6 * risk + 0.15 * age_centered + 0.25 * prev_apps), n).astype(float)

    channel_callcenter = channels == "callcenter"
    channel_partner = channels == "partner"
    channel_web = channels == "web"
    contact_logit = _contact_logit(
        risk=risk,
        sessions=sessions_30d,
        prev_contact=prev_contact,
        prev_apps=prev_apps,
        prev_util=prev_util,
        channel_callcenter=channel_callcenter,
        channel_partner=channel_partner,
        channel_web=channel_web,
    )
    csat_prev = np.clip(rng.normal(4.2 - 0.4 * _sigmoid(contact_logit) - 0.3 * p_long, 0.6, n), 1.0, 5.0)

    product_emb_1 = rng.normal(0.0, 1.0, n)
    product_emb_2 = rng.integers(0, 100, n).astype(float)

    return np.column_stack([
        age.astype(float),
        risk.astype(float),
        income.astype(float),
        sessions_30d.astype(float),
        clicks_7d.astype(float),
        n_products.astype(float),
        has_debt.astype(float),
        csat_prev.astype(float),
        prev_contact.astype(float),
        prev_repeat.astype(float),
        prev_apps.astype(float),
        prev_util.astype(float),
        product_emb_1.astype(float),
        product_emb_2.astype(float),
        channel_callcenter,
        channel_partner,
        channel_web,
        (regions == "B").astype(float),
        (regions == "C").astype(float),
        (regions == "D").astype(float),
    ])


def _contact_logit(
    *,
    risk: np.ndarray,
    sessions: np.ndarray,
    prev_contact: np.ndarray,
    prev_apps: np.ndarray,
    prev_util: np.ndarray,
    channel_callcenter: np.ndarray,
    channel_partner: np.ndarray,
    channel_web: np.ndarray,
) -> np.ndarray:
    """Contact score used by both the covariate and assignment models (app is the reference)."""
    return (
        -1.15
        + 2.20 * prev_contact
        + 0.35 * risk
        + 0.20 * prev_apps
        + 0.10 * prev_util
        + 0.05 * (sessions - 8.0)
        + 0.45 * channel_callcenter
        + 0.20 * channel_partner
        - 0.05 * channel_web
    )


def _cx_contact_logit(x: np.ndarray) -> np.ndarray:
    return _contact_logit(
        risk=x[:, _CX_COL["risk_latent"]],
        sessions=x[:, _CX_COL["sessions_30d"]],
        prev_contact=x[:, _CX_COL["prev_contact"]],
        prev_apps=x[:, _CX_COL["prev_apps"]],
        prev_util=x[:, _CX_COL["prev_util"]],
        channel_callcenter=x[:, _CX_COL["channel_callcenter"]],
        channel_partner=x[:, _CX_COL["channel_partner"]],
        channel_web=x[:, _CX_COL["channel_web"]],
    )


def _cx_repeat_logit(x: np.ndarray) -> np.ndarray:
    age = x[:, _CX_COL["age"]]
    risk = x[:, _CX_COL["risk_latent"]]
    prev_repeat = x[:, _CX_COL["prev_repeat"]]
    prev_apps = x[:, _CX_COL["prev_apps"]]
    prev_util = x[:, _CX_COL["prev_util"]]
    channel_callcenter = x[:, _CX_COL["channel_callcenter"]]
    channel_partner = x[:, _CX_COL["channel_partner"]]
    channel_web = x[:, _CX_COL["channel_web"]]

    return (
        -1.20
        + 1.30 * prev_repeat
        + 0.45 * ((age - 37.0) / 10.0)
        + 0.20 * risk
        + 0.35 * prev_apps
        + 0.15 * prev_util
        - 0.15 * channel_callcenter
        + 0.10 * channel_partner
        - 0.30 * channel_web
    )


def _cx_baseline_logit(x: np.ndarray) -> np.ndarray:
    age = x[:, _CX_COL["age"]]
    risk = x[:, _CX_COL["risk_latent"]]
    income = x[:, _CX_COL["income"]]
    clicks = x[:, _CX_COL["clicks_7d"]]
    prev_contact = x[:, _CX_COL["prev_contact"]]
    prev_repeat = x[:, _CX_COL["prev_repeat"]]
    prev_apps = x[:, _CX_COL["prev_apps"]]
    prev_util = x[:, _CX_COL["prev_util"]]
    channel_callcenter = x[:, _CX_COL["channel_callcenter"]]
    channel_partner = x[:, _CX_COL["channel_partner"]]
    channel_web = x[:, _CX_COL["channel_web"]]
    region_b = x[:, _CX_COL["region_B"]]
    region_c = x[:, _CX_COL["region_C"]]
    region_d = x[:, _CX_COL["region_D"]]
    sessions = x[:, _CX_COL["sessions_30d"]]

    p_long = _sigmoid(np.log(_CX_P_LONG_T2D / (1.0 - _CX_P_LONG_T2D)) + 0.10 * (sessions - 8.0) / 5.0)

    return (
        -0.37
        + 0.30 * risk
        + 0.20 * prev_contact
        + 0.15 * prev_repeat
        + 0.18 * ((age - 37.0) / 10.0)
        + 0.03 * (np.log1p(income) - np.log1p(85_000.0))
        + 0.02 * (clicks - 12.0) / 5.0
        + 1.10 * prev_apps
        + 1.35 * prev_util
        - 0.16 * channel_callcenter
        - 0.13 * channel_partner
        - 0.03 * channel_web
        - 0.10 * region_b
        - 0.20 * region_c
        - 0.30 * region_d
        - 0.55 * p_long
    )


def generate_multi_dml_cx_26(
    n: int = 100_000,
    seed: int = 42,
    include_oracle: bool = False,
    return_causal_data: bool = True,
    *,
    independent_streams: bool = True,
) -> Union[pd.DataFrame, CausalData]:
    r"""
    The notebook simulates overlapping ``contact`` and ``repeat`` actions. This
    packaged DGP resolves them into a mutually exclusive one-hot treatment:

    - ``control``
    - ``neg_contact_flg``
    - ``error_flg``
    - ``neg_contact_flg_error_flg``

    With independent random streams, the assignment law matches the notebook's
    independent Bernoulli contact and repeat mechanisms after overlap resolution.
    The shared multi-treatment generator integrates with ``CausalData``
    and the scenario tooling.

    By default, covariates and assignment/outcome innovations come from
    independent random streams. Setting ``independent_streams=False`` reuses
    the legacy covariate and model seeds for reproducing earlier simulations.
    In that mode the conditional assignment and outcome laws can differ from
    the oracle columns.

    Examples
    --------
    >>> df = generate_multi_dml_cx_26(n=256, seed=7, return_causal_data=False)
    >>> treatment_cols = ["control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg"]
    >>> bool(df[treatment_cols].sum(axis=1).eq(1).all())
    True
    >>> {"age", "prev_apps", "csat_prev", "y"}.issubset(df.columns)
    True

    Notes
    -----
    Write :math:`a(X)` for the contact logit and :math:`b(X)` for the repeat
    logit. The notebook first draws two conditionally independent Bernoulli
    actions,

    .. math::

        C \mid X \sim \operatorname{Bernoulli}(\sigma(a(X))), \qquad
        R \mid X \sim \operatorname{Bernoulli}(\sigma(b(X))),

    where :math:`\sigma(z) = 1 / (1 + e^{-z})`. In this packaged benchmark the
    pair :math:`(C, R)` is re-encoded as a one-hot treatment:

    .. math::

        D =
        \begin{cases}
        \text{control} & (C, R) = (0, 0), \\
        \text{neg\_contact\_flg} & (C, R) = (1, 0), \\
        \text{error\_flg} & (C, R) = (0, 1), \\
        \text{neg\_contact\_flg\_error\_flg} & (C, R) = (1, 1).
        \end{cases}

    Let :math:`p_c = \sigma(a(X))` and :math:`p_r = \sigma(b(X))`. Then the arm
    probabilities are

    .. math::

        \Pr(D=\text{control}\mid X) = (1-p_c)(1-p_r),

    .. math::

        \Pr(D=\text{neg\_contact\_flg}\mid X) = p_c (1-p_r),

    .. math::

        \Pr(D=\text{error\_flg}\mid X) = (1-p_c) p_r,

    .. math::

        \Pr(D=\text{neg\_contact\_flg\_error\_flg}\mid X) = p_c p_r.

    Equivalently, this is exactly the softmax model with class scores
    :math:`(0, a(X), b(X), a(X)+b(X))`, which is why the implementation passes
    ``g_d=[None, _cx_contact_logit, _cx_repeat_logit, lambda x: _cx_contact_logit(x) + _cx_repeat_logit(x)]``.

    The observed outcome uses a binary logit baseline :math:`g_y(X)` plus a
    class effect

    .. math::

        \operatorname{logit}\Pr(Y=1 \mid X, D)
        = g_y(X) + \theta(D),

    with :math:`\theta(\text{control}) = \theta(\text{neg\_contact\_flg}) = 0`
    and :math:`\theta(\text{error\_flg}) = \theta(\text{neg\_contact\_flg\_error\_flg}) = -0.65`.

    Worked overlap example: if :math:`a(X)=0.8` and :math:`b(X)=-0.2`, then
    :math:`p_c \approx 0.690` and :math:`p_r \approx 0.450`, giving arm
    probabilities approximately ``(0.170, 0.379, 0.140, 0.311)`` for
    ``(control, neg_contact_flg, error_flg, neg_contact_flg_error_flg)``.
    """
    covariate_seed = seed
    if independent_streams:
        covariate_seed, seed = _split_seeds(seed)

    def x_sampler(n_rows: int, n_features: int, _seed: int) -> np.ndarray:
        return _sample_multi_dml_cx_26_x(n_rows, n_features, covariate_seed)

    return generate_multitreatment(
        n=n,
        n_treatments=4,
        outcome_type="binary",
        alpha_y=0.0,
        theta=[0.0, 0.0, -0.65, -0.65],
        tau=[None, None, None, None],
        confounder_specs=_CX_CONFOUNDER_SPECS,
        x_sampler=x_sampler,
        g_y=_cx_baseline_logit,
        g_d=[
            None,
            _cx_contact_logit,
            _cx_repeat_logit,
            lambda x: _cx_contact_logit(x) + _cx_repeat_logit(x),
        ],
        random_state=seed,
        include_oracle=include_oracle,
        return_causal_data=return_causal_data,
        d_names=_CX_TREATMENT_NAMES,
    )
