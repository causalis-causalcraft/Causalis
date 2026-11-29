r"""
Data Generating Processes (DGPs) for the CUPED scenario.

This module provides pre-configured synthetic datasets for testing CUPED and
other regression-adjusted estimators. It includes complex, skewed outcomes
(Tweedie) and binary outcomes, both featuring pre-treatment covariates
calibrated to specific target correlations.
"""

from __future__ import annotations
from dataclasses import replace
import pandas as pd
from typing import Optional, Union
from causalis.data_contracts.causaldata import CausalData
from .functional import _generate_cuped_tweedie, generate_cuped_binary
from .preperiod import PreCorrSpec

_TWEEDIE_PRE_RESERVED_NAMES = {
    "y",
    "d",
    "tenure_months",
    "avg_sessions_week",
    "spend_last_month",
    "discount_rate",
    "platform_ios",
    "platform_web",
    "m",
    "m_obs",
    "tau_link",
    "g0",
    "g1",
    "cate",
    "user_id",
    "_latent_A",
}


def _resolve_second_pre_target(base_target: float, explicit_target: Optional[float]) -> float:
    if explicit_target is not None:
        return float(explicit_target)
    # Default to a slightly weaker second pre signal to reduce collinearity.
    return float(max(0.0, min(base_target, min(0.72, base_target - 0.10))))


def generate_cuped_tweedie_26(
    n: int = 20000,
    seed: int = 42,
    add_pre: bool = True,
    pre_name: str = "y_pre",
    pre_name_2: Optional[str] = None,
    pre_target_corr: float = 0.82,
    pre_target_corr_2: Optional[float] = None,
    pre_spec: Optional[PreCorrSpec] = None,
    include_oracle: bool = False,
    return_causal_data: bool = True,
    theta_log: float = 0.38
) -> Union[pd.DataFrame, CausalData]:
    r"""
    Gold standard Tweedie-like DGP with mixed marginals and structured HTE.

    This DGP generates a dataset representing a typical e-commerce scenario with
    many zeros and a heavy right tail (e.g., revenue). It features pre-treatment
    covariates ('y_pre', 'y_pre_2') that are calibrated to have a specific
    correlation with the post-treatment outcome.

    Notes
    -----
    Let `A` be a standard normal independent of the baseline covariates `X`.
    A purchase occurs with probability :math:`p(A)=\operatorname{expit}(5A)`.
    Given a purchase, revenue is Gamma with shape 2 and mean
    :math:`\exp(2+A+D\tau(X))` (the log mean is clipped to [-20, 20]).
    Expected revenue includes both factors. The oracle columns `g0`, `g1`
    and `cate` condition on the original `X` and integrate over `A`.

    The first history measures expected control revenue and the second
    measures expected purchases in ten opportunities. Both receive
    independent measurement errors. Noise scales are calibrated against
    control outcomes on a separate pilot. By default correlations use
    winsorized log1p of the nonnegative parts of the history and revenue.
    `df.attrs["preperiod"]` records each target, pilot correlation and
    realized control correlation; sampling variation and infeasible targets
    can yield differences. The outcome model is the same with either
    setting of `add_pre`.

    Examples
    --------
    >>> from causalis.dgp.causaldata import generate_cuped_tweedie_26
    >>> # Generate data with two pre-period covariates
    >>> data = generate_cuped_tweedie_26(n=1000, seed=42, return_causal_data=False)
    >>> print(data.columns.tolist())
    ['y', 'd', 'tenure_months', 'avg_sessions_week', 'spend_last_month', 'discount_rate', 'platform_ios', 'platform_web', 'y_pre', 'y_pre_2']

    Parameters
    ----------
    n : int, default=20000
        Number of samples to generate.
    seed : int, default=42
        Random seed.
    add_pre : bool, default=True
        Whether to add pre-period covariates.
    pre_name : str, default="y_pre"
        Name of the first pre-period covariate column.
    pre_name_2 : str, optional
        Name of the second pre-period covariate column.
        Defaults to `f"{pre_name}_2"`.
    pre_target_corr : float, default=0.82
        Target correlation between the first pre covariate and post-outcome y in control group.
    pre_target_corr_2 : float, optional
        Target correlation for the second pre covariate. Defaults to a
        moderate value based on `pre_target_corr` to reduce collinearity.
    pre_spec : PreCorrSpec, optional
        Detailed specification for pre-period calibration (transform, method, etc.).
    include_oracle : bool, default=False
        Whether to include oracle ground-truth columns like 'cate', 'propensity', etc.
    return_causal_data : bool, default=True
        Whether to return a CausalData object.
    theta_log : float, default=0.38
        The log-uplift theta parameter for the treatment effect.

    Returns
    -------
    pd.DataFrame or CausalData
    """
    measurements = []
    if add_pre:
        second_pre_name = pre_name_2 or f"{pre_name}_2"
        if second_pre_name == pre_name:
            raise ValueError("pre_name_2 must be different from pre_name.")
        for arg_name, col_name in (("pre_name", pre_name), ("pre_name_2", second_pre_name)):
            if col_name in _TWEEDIE_PRE_RESERVED_NAMES:
                raise ValueError(f"{arg_name}='{col_name}' collides with an existing generated column.")
        first_spec = pre_spec or PreCorrSpec(target_corr=pre_target_corr)
        second_target = _resolve_second_pre_target(first_spec.target_corr, pre_target_corr_2)
        measurements = [
            (pre_name, first_spec),
            (second_pre_name, replace(first_spec, target_corr=second_target)),
        ]
    return _generate_cuped_tweedie(n, seed, theta_log, measurements, include_oracle, return_causal_data)


def make_cuped_binary_26(
    n: int = 10000,
    seed: int = 42,
    add_pre: bool = True,
    pre_name: str = "y_pre",
    pre_target_corr: float = 0.65,
    pre_spec: Optional[PreCorrSpec] = None,
    include_oracle: bool = True,
    return_causal_data: bool = True,
    theta_logit: float = 0.38
) -> Union[pd.DataFrame, CausalData]:
    r"""
    Binary CUPED benchmark with richer confounders and structured HTE.

    This DGP generates a binary outcome (e.g., conversion) with a calibrated
    pre-period covariate.

    Notes
    -----
    The control logit is :math:`-1.4+f(X)+2.8A` with independent
    :math:`A\sim N(0,1)`. Treatment adds the heterogeneous shift
    :math:`\tau(X)`. The oracle columns condition on baseline `X` and
    integrate over `A`. The pre-period covariate measures the conditional
    control probability with independent noise. Its scale is calibrated on
    a separate control pilot. `df.attrs["preperiod"]` gives the target,
    pilot correlation and realized control correlation. Toggling `add_pre`
    preserves treatment and outcomes at the same seed.

    Examples
    --------
    >>> from causalis.dgp.causaldata import make_cuped_binary_26
    >>> data = make_cuped_binary_26(n=1000, seed=42, return_causal_data=False)
    >>> print(data.columns.tolist()[:7])
    ['y', 'd', 'tenure_months', 'spend_last_month', 'discount_rate', 'support_tickets', 'email_open_rate']

    Parameters
    ----------
    n : int, default=10000
        Number of samples to generate.
    seed : int, default=42
        Random seed.
    add_pre : bool, default=True
        Whether to add a pre-period covariate 'y_pre'.
    pre_name : str, default="y_pre"
        Name of the pre-period covariate column.
    pre_target_corr : float, default=0.65
        Target correlation between y_pre and post-outcome y in the control group.
    pre_spec : PreCorrSpec, optional
        Detailed specification for pre-period calibration (transform, method, etc.).
    include_oracle : bool, default=True
        Whether to include oracle columns like 'cate', 'g0', and 'g1'.
    return_causal_data : bool, default=True
        Whether to return a CausalData object.
    theta_logit : float, default=0.38
        Baseline log-odds uplift scale for heterogeneous treatment effects.

    Returns
    -------
    pd.DataFrame or CausalData
    """
    return generate_cuped_binary(
        n=n,
        seed=seed,
        add_pre=add_pre,
        pre_name=pre_name,
        pre_target_corr=pre_target_corr,
        pre_spec=pre_spec,
        include_oracle=include_oracle,
        return_causal_data=return_causal_data,
        theta_logit=theta_logit
    )
