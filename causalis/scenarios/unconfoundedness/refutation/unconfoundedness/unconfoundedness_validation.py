"""Unconfoundedness diagnostics focused on covariate balance (SMD)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData, CausalEstimate, MultiCausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from .._one_hot import is_one_hot
from ._balance_moments import (
    _feature_scale,
    _smd_from_moments,
    _validate_fitted_propensity,
    _weighted_moments,
)
from causalis.scenarios.unconfoundedness.refutation._shared import (
    _aligned_data_array,
    _normalize_score,
    _resolve_cluster_context,
)


@dataclass
class _BalanceInputs:
    """Normalized inputs used by balance diagnostics."""
    x: np.ndarray
    d: np.ndarray
    m_hat: np.ndarray
    w_bar: Optional[np.ndarray]
    names: List[str]
    score: str
    normalize: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


def _resolve_feature_names(names: Optional[List[str]], p: int) -> List[str]:
    """Return feature names or generate fallback labels for balance tables."""
    if names is not None:
        names_list = [str(name) for name in names]
        if len(names_list) == p:
            return names_list
    return [f"x{j + 1}" for j in range(p)]


def _extract_balance_inputs(
    *,
    data: CausalData,
    estimate: CausalEstimate,
    normalize: Optional[bool],
) -> _BalanceInputs:
    """Extract and validate balance-diagnostic arrays from estimate metadata."""
    missing = [name for name in estimate.confounders if name not in data.df.columns]
    if missing:
        raise ValueError("estimate.confounders are missing in data.get_df(): " + ", ".join(missing))

    diagnostic_data = estimate.diagnostic_data
    if diagnostic_data is None:
        raise ValueError(
            "Missing estimate.diagnostic_data. "
            "Fit IRM with store_diagnostics=True and call estimate() first."
        )

    m_hat_raw = getattr(diagnostic_data, "m_hat", None)
    if m_hat_raw is None:
        raise ValueError("estimate.diagnostic_data must include `m_hat`.")

    fitted_names = estimate.confounders or getattr(diagnostic_data, "x_names", None)
    names = list(fitted_names if fitted_names is not None else data.confounders)
    x_raw = getattr(diagnostic_data, "x", None)
    if x_raw is None:
        x_raw = _aligned_data_array(data, diagnostic_data, names)

    d_raw = getattr(diagnostic_data, "d", None)
    if d_raw is None:
        d_raw = _aligned_data_array(data, diagnostic_data, str(data.treatment_name))

    score_raw = getattr(diagnostic_data, "score", estimate.estimand)
    score = _normalize_score(score_raw)

    normalize_used = normalize
    if normalize_used is None:
        normalize_used = getattr(diagnostic_data, "normalize_ipw", None)
    if normalize_used is None:
        normalize_used = bool(estimate.model_options.get("normalize_ipw", False))

    x = np.asarray(x_raw, dtype=float)
    d = np.asarray(d_raw, dtype=float).ravel()
    m_hat = np.asarray(m_hat_raw, dtype=float).ravel()

    if x.ndim != 2:
        raise ValueError("Confounder matrix must be 2D with shape (n, p).")

    n, p = x.shape
    if d.size != n or m_hat.size != n:
        raise ValueError("Confounders, treatment, and propensity predictions must share row count n.")

    w_bar: Optional[np.ndarray] = None
    if score == "ATE":
        w_bar_raw = getattr(diagnostic_data, "w_bar", None)
        if w_bar_raw is None:
            model_ref = getattr(diagnostic_data, "_model", None)
            custom_weights = (
                estimate.model_options.get("se_approx_weight_norm", False)
                or estimate.model_options.get("uses_custom_weights", False)
                or getattr(model_ref, "_fit_weights_used_", False)
                or getattr(model_ref, "weights", None) is not None
            )
            if custom_weights:
                raise ValueError("Custom-weight balance requires saved diagnostic w_bar; refit with diagnostics.")
        if w_bar_raw is not None:
            w_bar = np.asarray(w_bar_raw, dtype=float).ravel()
            if w_bar.size != n:
                raise ValueError(
                    "diagnostic_data.w_bar must match the sample size n "
                    f"(got {w_bar.size}, expected {n})."
                )
            if not np.all(np.isfinite(w_bar)):
                raise ValueError("diagnostic_data.w_bar must contain only finite values.")

    # Canonical ATTE balance uses unnormalized ATT weights.
    if score == "ATTE":
        normalize_used = False

    context = _resolve_cluster_context(data, estimate, n)
    finite = np.isfinite(d) & np.isfinite(m_hat)
    for j in range(p):
        finite &= np.isfinite(x[:, j])
    if not np.any(finite):
        raise ValueError("No finite observations available for balance diagnostics.")
    if not np.all(finite):
        x, d, m_hat = x[finite], d[finite], m_hat[finite]
        w_bar = w_bar[finite] if w_bar is not None else None
        context = context.subset(finite)
    metadata = {**context.metadata, "weighting": "observation"}
    if context.codes is not None:
        counts = np.bincount(context.codes)
        treated = np.bincount(context.codes, weights=d, minlength=counts.size)
        metadata.update(
            n_treated_clusters=int(np.count_nonzero(treated > 0)),
            n_control_clusters=int(np.count_nonzero(treated < counts)),
            n_mixed_clusters=int(np.count_nonzero((treated > 0) & (treated < counts))),
            n_treated_only_clusters=int(np.count_nonzero(treated == counts)),
            n_control_only_clusters=int(np.count_nonzero(treated == 0)),
        )

    return _BalanceInputs(
        x=x,
        d=d,
        m_hat=m_hat,
        w_bar=w_bar,
        names=_resolve_feature_names(names, p),
        score=score,
        normalize=bool(normalize_used),
        metadata=metadata,
    )


def _balance_smd(
    inputs: _BalanceInputs,
    *,
    threshold: float,
) -> Dict[str, Any]:
    """Compute weighted and unweighted standardized mean differences."""
    x = inputs.x
    d = inputs.d
    m_hat = inputs.m_hat
    _validate_fitted_propensity(m_hat)
    scale = _feature_scale(x)

    n, p = x.shape

    if inputs.score == "ATE":
        target_w = inputs.w_bar if inputs.w_bar is not None else np.ones_like(d, dtype=float)
        w1 = target_w * d / m_hat
        w0 = target_w * (1.0 - d) / (1.0 - m_hat)
    else:
        w1 = d
        w0 = (1.0 - d) * (m_hat / (1.0 - m_hat))

    if inputs.normalize:
        w1_mean = float(np.mean(w1))
        w0_mean = float(np.mean(w0))
        w1 = w1 / (w1_mean if w1_mean != 0.0 else 1.0)
        w0 = w0 / (w0_mean if w0_mean != 0.0 else 1.0)

    s1 = float(np.sum(w1))
    s0 = float(np.sum(w0))
    if s1 <= 0.0 or s0 <= 0.0:
        raise RuntimeError("Degenerate weights: zero total mass in a pseudo-population.")

    mu1, var1 = _weighted_moments(x, w1, s1, scale)
    mu0, var0 = _weighted_moments(x, w0, s0, scale)
    smd_weighted = _smd_from_moments(mu_a=mu1, var_a=var1, mu_b=mu0, var_b=var0)

    mask1 = d.astype(bool)
    mask0 = ~mask1
    mu1_u, var1_u = _weighted_moments(x, mask1, mask1.sum(), scale)
    mu0_u, var0_u = _weighted_moments(x, mask0, mask0.sum(), scale)
    smd_unweighted = _smd_from_moments(mu_a=mu1_u, var_a=var1_u, mu_b=mu0_u, var_b=var0_u)

    available = ~np.isnan(smd_weighted)
    if np.any(available):
        frac_violations = float(np.mean(smd_weighted[available] >= float(threshold)))
        smd_max = float(np.max(smd_weighted[available]))
        balance_pass = bool((frac_violations < 0.10) and (smd_max < 2.0 * float(threshold)))
    else:
        frac_violations = 0.0
        balance_pass = True
        smd_max = float("nan")

    return {
        "smd_weighted": smd_weighted,
        "smd_unweighted": smd_unweighted,
        "smd_max": smd_max,
        "frac_violations": frac_violations,
        "pass": balance_pass,
        "meta": {"n": int(n), "p": int(p), **inputs.metadata},
    }


def _grade(value: float, warn: float, strong: float) -> str:
    """Map a scalar diagnostic value to a traffic-light severity flag."""
    if value is None or np.isnan(value):
        return "NA"
    value_f = float(value)
    if value_f < warn:
        return "GREEN"
    if value_f < strong:
        return "YELLOW"
    return "RED"


def run_unconfoundedness_diagnostics(
    data: CausalData | MultiCausalData,
    estimate: CausalEstimate | MultiCausalEstimate,
    *,
    threshold: float = 0.10,
    normalize: Optional[bool] = None,
    return_summary: bool = True,
) -> Dict[str, Any]:
    r"""Run covariate-balance diagnostics implied by unconfoundedness.

    For one-hot estimates each balance table has one column per baseline contrast.

    The diagnostic compares the treated and control pseudo-populations induced
    by the estimated propensity score. For ATE, the effective weights are

    .. math::

        w_{1i} = \bar w_i \frac{D_i}{\hat m_i},
        \qquad
        w_{0i} = \bar w_i \frac{1-D_i}{1-\hat m_i},

    while for ATTE this implementation uses

    .. math::

        w_{1i} = D_i,
        \qquad
        w_{0i} = (1-D_i)\frac{\hat m_i}{1-\hat m_i}.

    For each confounder :math:`X_j`, the weighted standardized mean
    difference is

    .. math::

        \mathrm{SMD}_j =
        \frac{|\mu_{1j}^{(w)} - \mu_{0j}^{(w)}|}
        {\sqrt{(s_{1j}^{2,(w)} + s_{0j}^{2,(w)}) / 2}}.

    Smaller weighted SMDs indicate closer means for the supplied covariates.
    A common rule of thumb is to aim for :math:`|\mathrm{SMD}| < 0.10`.
    Include a nonlinear term or interaction as a covariate to assess the
    balance of its mean.

    SMDs are descriptive, observation-weighted quantities for IID and clustered
    data alike. Unequal cluster sizes retain their observation weights; cluster
    support counts are included in ``meta`` without changing the SMD denominator.

    Parameters
    ----------
    data : CausalData or MultiCausalData
        Dataset used to fit the estimator.
    estimate : CausalEstimate or MultiCausalEstimate
        Effect estimate with ``diagnostic_data`` containing propensity and, when
        available, weight information.
    threshold : float, default 0.10
        SMD threshold used for warnings and pass/fail summaries.
    normalize : bool, optional
        Override whether pseudo-population weights are mean-normalized.
    return_summary : bool, default True
        Include a compact summary table in the returned payload.

    Returns
    -------
    Dict[str, Any]
        Diagnostic report with weighted balance tables, severity flags, and an
        optional summary DataFrame.

    Raises
    ------
    ValueError
        If required diagnostic arrays are missing or have incompatible shapes.
    RuntimeError
        If balance weights collapse to zero total mass.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    >>> from causalis.dgp import obs_linear_26_dataset
    >>> from causalis.scenarios.unconfoundedness.model import IRM
    >>> data = obs_linear_26_dataset(
    ...     n=1000,
    ...     seed=3141,
    ...     include_oracle=False,
    ...     return_causal_data=True,
    ... )
    >>> irm = IRM(
    ...     data=data,
    ...     ml_g=RandomForestRegressor(
    ...         n_estimators=200,
    ...         max_depth=6,
    ...         min_samples_leaf=5,
    ...         random_state=3141,
    ...     ),
    ...     ml_m=RandomForestClassifier(
    ...         n_estimators=200,
    ...         max_depth=6,
    ...         min_samples_leaf=5,
    ...         random_state=3141,
    ...     ),
    ...     n_folds=3,
    ...     random_state=3141,
    ... )
    >>> estimate = irm.fit().estimate(score="ATE")
    >>> report = run_unconfoundedness_diagnostics(data, estimate)
    >>> report["balance"]["smd_max"]  # doctest: +SKIP
    >>> report["balance"]["worst_features"].head()  # doctest: +SKIP
    """
    if is_one_hot(estimate) or is_one_hot(data):
        from ._multi_unconfoundedness_validation import run_unconfoundedness_diagnostics as run_multi_balance
        return run_multi_balance(data, estimate, threshold=threshold, normalize=normalize, return_summary=return_summary)
    inputs = _extract_balance_inputs(
        data=data,
        estimate=estimate,
        normalize=normalize,
    )
    balance = _balance_smd(inputs, threshold=threshold)

    smd = pd.Series(balance["smd_weighted"], index=inputs.names, dtype=float, name="SMD_weighted")
    smd_unweighted = pd.Series(
        balance["smd_unweighted"], index=inputs.names, dtype=float, name="SMD_unweighted"
    )
    worst = smd.sort_values(ascending=False).head(10)

    smd_warn = float(threshold)
    smd_strong = 2.0 * float(threshold)
    viol_warn = 0.10
    viol_strong = 0.25

    flags = {
        "balance_max_smd": _grade(float(balance["smd_max"]), smd_warn, smd_strong),
        "balance_violations": _grade(float(balance["frac_violations"]), viol_warn, viol_strong),
    }

    level = {"NA": -1, "GREEN": 0, "YELLOW": 1, "RED": 2}
    inv_level = {value: key for key, value in level.items()}
    overall_flag = inv_level[max(level.get(flag, -1) for flag in flags.values())]

    report: Dict[str, Any] = {
        "params": {
            "score": inputs.score,
            "normalize": inputs.normalize,
            "smd_threshold": float(threshold),
        },
        "balance": {
            "smd": smd,
            "smd_unweighted": smd_unweighted,
            "smd_max": float(balance["smd_max"]),
            "frac_violations": float(balance["frac_violations"]),
            "pass": bool(balance["pass"]),
            "worst_features": worst,
        },
        "flags": flags,
        "overall_flag": overall_flag,
        "meta": balance["meta"],
    }

    if return_summary:
        report["summary"] = pd.DataFrame(
            [
                {
                    "metric": "balance_max_smd",
                    "value": float(balance["smd_max"]),
                    "flag": flags["balance_max_smd"],
                },
                {
                    "metric": "balance_frac_violations",
                    "value": float(balance["frac_violations"]),
                    "flag": flags["balance_violations"],
                },
            ]
        )

    return report


def validate_unconfoundedness_balance(
    data: CausalData | MultiCausalData,
    estimate: CausalEstimate | MultiCausalEstimate,
    *,
    threshold: float = 0.1,
    normalize: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return weighted and unweighted balance measures and weighting settings."""
    if is_one_hot(estimate) or is_one_hot(data):
        from ._multi_unconfoundedness_validation import validate_unconfoundedness_balance as validate_multi_balance
        return validate_multi_balance(data, estimate, threshold=threshold, normalize=normalize)
    report = run_unconfoundedness_diagnostics(
        data, estimate, threshold=threshold, normalize=normalize, return_summary=False,
    )
    return {
        **report["balance"],
        "score": report["params"]["score"],
        "normalized": report["params"]["normalize"],
        "threshold": threshold,
        "treatment_names": data.treatment_names,
        "baseline_treatment": 0,
    }


__all__ = ["run_unconfoundedness_diagnostics", "validate_unconfoundedness_balance"]
