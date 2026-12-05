r"""Sensitivity analysis for scalar and one-hot IRM treatments.

Input adaptation, numerical inference, benchmark refits, decision policy, and
report rendering live in separate private modules. This facade preserves the
established imports and owns the caching performed by standalone analyses.

Confounder strengths follow Chernozhukov et al. (2022), "Long Story Short":
``cf_y`` is the share of short-model residual outcome variance explained by
the omitted confounder. ``cf_d = 1 - R^2_{alpha ~ alpha_s}`` is the share of
long Riesz-representer variance not explained by the short representer.
The bias bound is
``abs(rho) * sqrt(sigma2 * nu2) * sqrt(cf_y * cf_d / (1 - cf_d))``.
"""

from __future__ import annotations
from typing import Any, Dict
import pandas as pd
from causalis.data_contracts import CausalData, MultiCausalData
from causalis.shared.sensitivity_params import bias_factor, resolve_strength_aliases
import numpy as np
from causalis.scenarios.unconfoundedness import _sensitivity_core as core
from causalis.scenarios.unconfoundedness._sensitivity_inputs import (
    ResolvedEstimate,
    compute_irm_sensitivity_elements,
    resolve_estimate,
)
from .._one_hot import is_one_hot
from . import _multi_sensitivity as multi
from ._sensitivity_benchmark import (
    _calibrate_benchmark_gain_statistics,
    sensitivity_benchmark as _binary_benchmark,
    sensitivity_benchmark_group as _binary_benchmark_group,
)
from ._sensitivity_protocol import run_sensitivity_protocol
from . import _sensitivity_reporting as reporting
from ._sensitivity_reporting import format_bias_aware_summary

__all__ = [
    "compute_bias_aware_ci",
    "sensitivity_analysis",
    "sensitivity_benchmark",
    "sensitivity_benchmark_group",
    "run_sensitivity_protocol",
    "get_sensitivity_summary",
    "interpret_sensitivity_analysis",
]


def _analyze(
    effect: Any,
    *,
    cf_y: float | None = None,
    cf_d: float | None = None,
    rho: float,
    H0: float,
    alpha: float,
    use_signed_rr: bool,
    r2_y: float | None = None,
    r2_d: float | None = None,
) -> tuple[ResolvedEstimate, dict[str, Any]]:
    if use_signed_rr:
        raise ValueError(
            "use_signed_rr=True is unsupported: the quadratic construction is not a valid sensitivity bound."
        )
    cf_y, cf_d = resolve_strength_aliases(
        cf_y=cf_y, cf_d=cf_d, r2_y=r2_y, r2_d=r2_d
    )
    bias_factor(cf_y, cf_d)  # Validate the shared public domain [0, 1).
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    estimate = resolve_estimate(effect, alpha)
    core.validate_inference(estimate.theta, estimate.se, alpha)
    context = core.prepare_sensitivity_context(
        theta=estimate.theta, se=estimate.se, alpha=alpha, elements=estimate.elements()
    )
    result = core.evaluate_sensitivity(
        context, cf_y=float(cf_y), cf_d=float(cf_d), rho=float(rho), H0=float(H0)
    )
    return estimate, result


def compute_bias_aware_ci(
    effect_estimation: Dict[str, Any] | Any,
    context=None,
    *,
    cf_y: float | None = None,
    cf_d: float | np.ndarray | None = None,
    rho: float | np.ndarray = 1.0,
    H0: float = 0.0,
    alpha: float = 0.05,
    use_signed_rr: bool = False,
    r2_y: float | None = None,
    r2_d: float | None = None,
) -> Dict[str, Any]:
    r"""Compute orthogonal bias-aware confidence intervals for IRM.

    One-hot ATE and ATTE return a pointwise interval for each active arm
    versus control in fitted order. Each arm may have its own ``cf_d`` and
    ``rho``. For one-hot estimates, the optional ``context`` can supply matching
    fitted data, a model, an estimate, or a dictionary with those objects.

    The bound width is
    ``abs(rho) * sqrt(sigma2 * nu2 * cf_y * cf_d / (1-cf_d))``.
    ``cf_y`` is the explained residual outcome share in [0, 1); ``cf_d`` is
    the Riesz-representer strength in [0, 1). There is no additional odds
    transformation of the outcome channel.

    Bias-aware inference uses complete, finite influence-function vectors.
    One-hot snapshots can recover missing vectors from saved outcomes,
    treatment assignments and nuisance predictions. A legacy one-hot result
    with only effects and standard errors can report the sampling interval
    when the requested confounding width is zero.
    ``RV`` and ``RVa`` use equal strength ``cf_y=cf_d``; ``RVa`` accounts for
    the changing standard error of the relevant bound. Unattainable robustness
    values (e.g. rho=0 for an initially significant effect) are NaN.
    ``alpha`` is a two-sided significance level. ``use_signed_rr=True`` is
    rejected because the former quadratic construction is not a valid bias
    bound in this framework. The result dictionary retains its existing keys.

    Stored cluster membership automatically selects joint one-way CR1
    covariance and Student's t reference with G-1 degrees of freedom. The
    sensitivity moments and confounding widths remain observation weighted.
    ``r2_y`` and ``r2_d`` are deprecated aliases, used directly without
    an odds conversion; do not pass a canonical name and its alias together.
    """

    if is_one_hot(effect_estimation) or is_one_hot(context):
        return multi.compute_bias_aware_ci(
            effect_estimation, context, cf_y=cf_y, cf_d=cf_d, rho=rho, H0=H0, alpha=alpha,
            use_signed_rr=use_signed_rr, r2_y=r2_y, r2_d=r2_d,
        )
    if context is not None:
        raise TypeError("A separate context is supported only for one-hot sensitivity.")
    _, result = _analyze(
        effect_estimation,
        cf_y=cf_y,
        cf_d=cf_d,
        r2_y=r2_y,
        r2_d=r2_d,
        rho=rho,
        H0=H0,
        alpha=alpha,
        use_signed_rr=use_signed_rr,
    )
    return result


def sensitivity_analysis(
    effect_estimation: Dict[str, Any] | Any,
    context=None,
    *,
    cf_y: float | None = None,
    cf_d: float | np.ndarray | None = None,
    rho: float | np.ndarray = 1.0,
    H0: float = 0.0,
    alpha: float = 0.05,
    use_signed_rr: bool = False,
    r2_y: float | None = None,
    r2_d: float | None = None,
) -> Dict[str, Any]:
    r"""Compute bias-aware components and cache them.

    For one-hot ATE and ATTE the reported bounds and robustness values are
    pointwise for each active arm compared with the fitted control.

    This function turns a fitted estimate into a simple hidden-confounding
    stress test. In the default mode, the bound width is

    .. math::

        |\rho| \cdot \sqrt{\sigma^2 \nu^2}
        \cdot
        \sqrt{cf_y\frac{cf_d}{1-cf_d}},

    so the reported confounding interval is

    .. math::

        [\theta - \text{bound\_width}, \theta + \text{bound\_width}].

    Here :math:`cf_y` controls how much residual outcome variation an omitted
    confounder could explain. :math:`cf_d = 1 - R^2_{\alpha \sim \alpha_s}`
    measures the share of long Riesz-representer variance unexplained by the
    short representer, and :math:`|\rho|` sets their adversity. The sign of
    rho does not change these symmetric bounds.

    Parameters
    ----------
    effect_estimation : CausalEstimate, MultiCausalEstimate, fitted estimator or dict
        ATE or ATTE estimate, a fitted estimator with an estimate, or a
        dictionary containing estimate information.
    context : CausalData, MultiCausalData, fitted estimator, MultiCausalEstimate or dict, optional
        Additional fitted data, model, or estimate information for one-hot
        sensitivity. Leave this unset for scalar binary treatments.
    cf_y : float
        Explained residual outcome share in [0, 1), without an odds transformation.
        Defaults to zero for one-hot treatments.
    cf_d : float or ndarray
        Riesz-representer strength in [0, 1). For one-hot treatments, pass a
        shared scalar or one value per active arm in fitted order. Defaults
        to zero for one-hot treatments.
    rho : float or ndarray, default 1.0
        Correlation parameter in [-1, 1]. For one-hot treatments, pass a
        shared scalar or one value per active arm in fitted order.
    H0 : float, default 0.0
        Null hypothesis for robustness values.
    alpha : float, default 0.05
        Significance level.
    use_signed_rr : bool, default False
        Retained for signature compatibility. True is rejected because the former
        quadratic construction is not a valid sensitivity bound.
    r2_y : float, optional
        Deprecated alias for ``cf_y``, used directly without conversion.
    r2_d : float or ndarray, optional
        Deprecated alias for ``cf_d``, used directly without conversion.

    Returns
    -------
    dict
        Dictionary with bias-aware results:
          - theta, se, alpha, z
          - sampling_ci
          - theta_bounds_cofounding = (theta - bound_width, theta + bound_width)
          - bias_aware_ci = faithful CI for the bounds
          - max_bias and components (sigma2, nu2)
          - params (cf_y, cf_d, rho, use_signed_rr)

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    >>> from causalis.dgp import obs_linear_26_dataset
    >>> from causalis.scenarios.unconfoundedness.model import IRM
    >>> data = obs_linear_26_dataset(
    ...     n=3000,
    ...     seed=3141,
    ...     include_oracle=False,
    ...     return_causal_data=True,
    ... )
    >>> irm = IRM(
    ...     data=data,
    ...     ml_g=RandomForestRegressor(
    ...         n_estimators=200,
    ...         max_depth=6,
    ...         min_samples_leaf=20,
    ...         random_state=3141,
    ...     ),
    ...     ml_m=RandomForestClassifier(
    ...         n_estimators=200,
    ...         max_depth=6,
    ...         min_samples_leaf=20,
    ...         random_state=3141,
    ...     ),
    ...     n_folds=3,
    ...     random_state=3141,
    ... )
    >>> estimate = irm.fit().estimate(score="ATE")
    >>> out = sensitivity_analysis(estimate, cf_y=0.02, cf_d=0.02, rho=1.0)
    >>> lower, upper = out["theta_bounds_cofounding"]
    >>> ci_lower, ci_upper = out["bias_aware_ci"]
    >>> ci_lower <= lower < out["theta"] < upper <= ci_upper
    True
    """

    if is_one_hot(effect_estimation) or is_one_hot(context):
        return multi.sensitivity_analysis(
            effect_estimation, context, cf_y=cf_y, cf_d=cf_d, rho=rho, H0=H0, alpha=alpha,
            use_signed_rr=use_signed_rr, r2_y=r2_y, r2_d=r2_d,
        )
    if context is not None:
        raise TypeError("A separate context is supported only for one-hot sensitivity.")
    estimate, raw = _analyze(
        effect_estimation,
        cf_y=cf_y,
        cf_d=cf_d,
        r2_y=r2_y,
        r2_d=r2_d,
        rho=rho,
        H0=H0,
        alpha=alpha,
        use_signed_rr=use_signed_rr,
    )
    result = reporting._wrap_sensitivity_result(raw, label=estimate.label)
    estimate.cache_result(result)
    return result


def interpret_sensitivity_analysis(
    effect_estimation: Dict[str, Any] | Any,
    context=None,
    *,
    cf_y: float | None = None,
    cf_d: float | np.ndarray | None = None,
    rho: float | np.ndarray = 1.0,
    H0: float = 0.0,
    alpha: float = 0.05,
    use_signed_rr: bool = False,
    r2_y: float | None = None,
    r2_d: float | None = None,
) -> Dict[str, Any]:
    """Run sensitivity analysis and return a structured interpretation.

    With one-hot treatments ``by_comparison`` maps each fitted contrast label
    to its own interpretation and summary in treatment order.

    Parameters
    ----------
    effect_estimation : CausalEstimate, MultiCausalEstimate, fitted estimator or dict
        ATE or ATTE estimate, a fitted estimator with an estimate, or a
        dictionary containing estimate information.
    context : CausalData, MultiCausalData, fitted estimator, MultiCausalEstimate or dict, optional
        Additional fitted data, model, or estimate information for one-hot
        sensitivity. Leave this unset for scalar binary treatments.
    cf_y : float
        Explained short-model residual outcome share in [0, 1).
        Defaults to zero for one-hot treatments.
    cf_d : float or ndarray
        Unexplained long Riesz-representer variance share in [0, 1). For
        one-hot treatments, pass a shared scalar or one value per active arm
        in fitted order. Defaults to zero for one-hot treatments.
    rho : float or ndarray, default 1.0
        Correlation parameter for unobserved confounding in [-1, 1]. For
        one-hot treatments, pass a shared scalar or one value per active arm
        in fitted order.
    H0 : float, default 0.0
        Null hypothesis used for significance checks.
    alpha : float, default 0.05
        Significance level.
    use_signed_rr : bool, default False
        Retained for signature compatibility; True is unsupported and rejected.
    r2_y : float, optional
        Deprecated alias for ``cf_y``, used directly without conversion.
    r2_d : float or ndarray, optional
        Deprecated alias for ``cf_d``, used directly without conversion.

    Returns
    -------
    Dict[str, Any]
        Dictionary with:
          - raw: the output of ``sensitivity_analysis(...)``
          - interpretation: machine-readable interpretation fields
          - summary: compact human-readable interpretation

    Notes
    -----
    This function wraps `sensitivity_analysis` and provides a textual
    interpretation of the results, including whether the estimate remains
    significant under the assumed confounding.

    Examples
    --------
    >>> from causalis.scenarios.unconfoundedness.refutation.unconfoundedness import interpret_sensitivity_analysis
    >>> # Assuming 'estimate' is a fitted CausalEstimate
    >>> interpretation = interpret_sensitivity_analysis(estimate, cf_y=0.01, cf_d=0.01) # doctest: +SKIP
    >>> print(interpretation["summary"]) # doctest: +SKIP
    """

    result = sensitivity_analysis(
        effect_estimation, context,
        cf_y=cf_y,
        cf_d=cf_d,
        r2_y=r2_y,
        r2_d=r2_d,
        rho=rho,
        H0=H0,
        alpha=alpha,
        use_signed_rr=use_signed_rr,
    )
    if is_one_hot(result):
        return multi._interpret(result)
    return reporting.interpret_result(result)


def get_sensitivity_summary(effect_estimation: Any, context: Any = None, label: str | None = None) -> str | None:
    """Format the stored analysis or the sampling-only summary for the fitted treatment mode.

    The optional ``context`` supplies fitted data, model, or estimate information
    for one-hot sensitivity.
    """
    if is_one_hot(effect_estimation) or is_one_hot(context):
        return multi.get_sensitivity_summary(effect_estimation, context, label=label)
    if context is not None:
        raise TypeError("A separate context is supported only for one-hot sensitivity.")
    return reporting.get_sensitivity_summary(effect_estimation, label=label)


def sensitivity_benchmark(
    effect_estimation: Any, data: CausalData | MultiCausalData | list[str] | None = None,
    benchmarking_set: list[str] | str | dict | None = None, fit_args: dict | None = None,
) -> pd.DataFrame:
    """Omit features individually with explicit data, or jointly using the legacy one-hot form."""
    if is_one_hot(effect_estimation) or is_one_hot(data):
        if isinstance(data, list):
            if benchmarking_set is not None:
                if fit_args is not None or not isinstance(benchmarking_set, dict):
                    raise TypeError("Pass fit_args once with the two-argument one-hot benchmark form.")
                fit_args = benchmarking_set
            benchmarking_set, data = data, None
        return multi.benchmark_refits(effect_estimation, data, benchmarking_set, fit_args, grouped=data is None)
    return _binary_benchmark(effect_estimation, data, benchmarking_set, fit_args)


def sensitivity_benchmark_group(
    effect_estimation: Any, data: CausalData | MultiCausalData,
    benchmarking_group: list[str], fit_args: dict | None = None,
) -> pd.DataFrame:
    """Omit all named confounders in one short fit, covering every treatment contrast."""
    if is_one_hot(effect_estimation) or is_one_hot(data):
        return multi.benchmark_refits(effect_estimation, data, benchmarking_group, fit_args, grouped=True)
    return _binary_benchmark_group(effect_estimation, data, benchmarking_group, fit_args)
