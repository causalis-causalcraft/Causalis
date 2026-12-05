from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypeGuard, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from causalis.data_contracts.causaldata import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData
from causalis.data_contracts.sensitivity_analysis_result import SensitivityAnalysisResult
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.scenarios.unconfoundedness import _sensitivity_core as core
from .. import _one_hot
from . import _sensitivity_benchmark as benchmark
from . import _sensitivity_protocol as protocol
from . import _sensitivity_reporting as reporting
from causalis.shared.sensitivity_params import (
    bias_factor as _bias_factor,
    resolve_strength_aliases as _resolve_strength_aliases,
    robustness_value as _robustness_value,
)

__all__ = [
    "sensitivity_analysis",
    "get_sensitivity_summary",
    "sensitivity_benchmark",
    "compute_bias_aware_ci",
    "sensitivity_benchmark_group",
    "run_sensitivity_protocol",
    "interpret_sensitivity_analysis",
]

def __getattr__(name: str):
    if name in {"sensitivity_benchmark_group", "run_sensitivity_protocol", "interpret_sensitivity_analysis"}:
        from . import sensitivity
        return getattr(sensitivity, name)
    raise AttributeError(name)

_ESSENTIALLY_ZERO = 1e-32


def _is_one_hot_data(obj: object) -> TypeGuard[CausalData | MultiCausalData]:
    return isinstance(obj, (CausalData, MultiCausalData)) and len(obj.treatment_names) > 1


def _is_model_like(obj: Any) -> bool:
    return hasattr(obj, "coef_") and hasattr(obj, "se_")


def _is_estimate_like(obj: Any) -> bool:
    return hasattr(obj, "value") and hasattr(obj, "diagnostic_data")


def _to_1d_float(x: Any, *, name: str = "value") -> np.ndarray:
    if x is None:
        raise ValueError(f"{name} must not be None.")
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(-1)


def _broadcast_to_length(x: Any, length: int, *, name: str) -> np.ndarray:
    arr = _to_1d_float(x, name=name)
    if arr.size == 1 and length > 1:
        return np.repeat(arr, length)
    if arr.size != length:
        raise ValueError(f"{name} must have length {length}, got {arr.size}.")
    return arr


def _ci_to_2d(ci: Any, j: int) -> np.ndarray:
    ci_arr = np.asarray(ci, dtype=float)
    if ci_arr.ndim == 1:
        if ci_arr.size != 2:
            raise ValueError("sampling_ci as 1D must have length 2.")
        return np.tile(ci_arr.reshape(1, 2), (j, 1))
    if ci_arr.ndim == 2:
        if ci_arr.shape == (j, 2):
            return ci_arr
        if ci_arr.shape == (2, j):
            return ci_arr.T
    raise ValueError(
        f"sampling_ci must have shape (2,), ({j}, 2), or (2, {j}); got {ci_arr.shape}."
    )


def _build_sampling_ci(theta: np.ndarray, se: np.ndarray, alpha: float) -> np.ndarray:
    z = float(norm.ppf(1 - alpha / 2.0))
    if not np.isfinite(z):
        return np.column_stack([theta, theta])
    return np.column_stack([theta - z * se, theta + z * se])


def _maybe_squeeze_scalar(x: Any, *, j: int) -> Any:
    if j != 1:
        return x
    if isinstance(x, tuple) and len(x) == 2:
        return float(x[0]), float(x[1])
    arr = np.asarray(x)
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim == 1 and arr.size == 1:
        return float(arr[0])
    if arr.ndim == 2 and arr.shape == (1, 2):
        return float(arr[0, 0]), float(arr[0, 1])
    return x


def _squeeze_result_if_scalar(out: Dict[str, Any], *, j: int) -> Dict[str, Any]:
    if j != 1:
        return out

    squeezed = dict(out)
    for key in ("theta", "se", "max_bias_base", "max_bias", "bound_width", "nu2", "rv", "rva"):
        arr = np.asarray(squeezed[key], dtype=float).reshape(-1)
        squeezed[key] = float(arr[0]) if arr.size else np.nan

    for key in ("sampling_ci", "theta_bounds_cofounding", "bias_aware_ci"):
        arr = np.asarray(squeezed[key], dtype=float).reshape(1, 2)
        squeezed[key] = float(arr[0, 0]), float(arr[0, 1])

    labels = squeezed.get("contrast_labels")
    if isinstance(labels, (list, tuple, np.ndarray)) and len(labels) == 1:
        squeezed["contrast_labels"] = str(labels[0])

    return squeezed


def _stack_ci_bounds(lower: Any, upper: Any, *, j: int) -> np.ndarray:
    lo = _broadcast_to_length(lower, j, name="ci_lower_absolute")
    hi = _broadcast_to_length(upper, j, name="ci_upper_absolute")
    return np.column_stack([lo, hi])


def _extract_model_ci(model: Any, alpha: float) -> Any:
    confint_cached = getattr(model, "confint_", None)
    if confint_cached is not None:
        return confint_cached

    if not hasattr(model, "confint"):
        return None

    ci_obj = None
    try:
        ci_obj = model.confint(alpha=alpha)
    except TypeError:
        try:
            ci_obj = model.confint()
        except Exception:
            ci_obj = None
    except Exception:
        ci_obj = None

    if isinstance(ci_obj, pd.DataFrame):
        arr = ci_obj.to_numpy(dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    return ci_obj


def _resolve_input_context(effect_estimation: Any, context: Any = None) -> Dict[str, Any]:
    model = None
    estimate = None
    data = None
    diag = None
    effect_dict = effect_estimation if isinstance(effect_estimation, dict) else None

    if isinstance(effect_estimation, dict):
        model = effect_estimation.get("model")
        estimate_candidate = effect_estimation.get("estimate")
        if estimate_candidate is not None and _is_estimate_like(estimate_candidate):
            estimate = estimate_candidate

        data_candidate = effect_estimation.get("data", effect_estimation.get("data_contracts"))
        if _is_one_hot_data(data_candidate):
            data = data_candidate

        diag = effect_estimation.get("diagnostic_data")
    elif _is_estimate_like(effect_estimation):
        estimate = effect_estimation
        diag = getattr(effect_estimation, "diagnostic_data", None)
    elif _is_model_like(effect_estimation):
        model = effect_estimation
    elif _is_one_hot_data(effect_estimation):
        data = effect_estimation

    if context is not None:
        if _is_one_hot_data(context):
            data = context
        elif _is_estimate_like(context):
            estimate = context
            diag = getattr(context, "diagnostic_data", diag)
        elif isinstance(context, dict):
            model = context.get("model", model)
            estimate_candidate = context.get("estimate")
            if estimate_candidate is not None and _is_estimate_like(estimate_candidate):
                estimate = estimate_candidate
            data_candidate = context.get("data", context.get("data_contracts"))
            if _is_one_hot_data(data_candidate):
                data = data_candidate
            diag = context.get("diagnostic_data", diag)
        elif _is_model_like(context):
            model = context

    if estimate is not None:
        diag = getattr(estimate, "diagnostic_data", None)

    if data is None and estimate is not None:
        data_candidate = getattr(estimate, "data", getattr(estimate, "data_contracts", None))
        if _is_one_hot_data(data_candidate):
            data = data_candidate

    if model is not None:
        model_data = getattr(model, "data", getattr(model, "data_contracts", None))
        if data is None and _is_one_hot_data(model_data):
            data = model_data
        if diag is None and estimate is None:
            diag = getattr(model, "diagnostic_data", None)

    return {
        "model": model,
        "estimate": estimate,
        "data": data,
        "diag": diag,
        "effect_dict": effect_dict,
    }


def _validate_estimate_data_alignment(
    *,
    estimate: Optional[Any],
    data: CausalData | MultiCausalData | None,
) -> None:
    if estimate is None or data is None:
        return

    outcome_est = getattr(estimate, "outcome", None)
    if outcome_est is not None and str(outcome_est) != data.outcome_name:
        raise ValueError(
            "estimate.outcome must match data.outcome_name "
            f"({outcome_est!r} != {data.outcome_name!r})."
        )

    treatments_est = getattr(estimate, "treatment", None)
    if treatments_est is None:
        return

    est_names = [str(name) for name in list(treatments_est)]
    data_names = [str(name) for name in list(data.treatment_names)]
    if est_names and est_names != data_names:
        raise ValueError(
            "estimate.treatment must match data.treatment_names in the same order "
            f"({est_names!r} != {data_names!r})."
        )


def _labels_from_treatments(treatment_names: List[str], j: int) -> Optional[List[str]]:
    if len(treatment_names) < j + 1:
        return None
    baseline = str(treatment_names[0])
    return [f"{str(name)} vs {baseline}" for name in treatment_names[1 : j + 1]]


def _infer_contrast_labels(
    *,
    estimate: Optional[Any],
    model: Optional[Any],
    data: CausalData | MultiCausalData | None,
    j: int,
) -> List[str]:
    if estimate is not None:
        contrast_labels = getattr(estimate, "contrast_labels", None)
        if contrast_labels is not None:
            labels = [str(label) for label in list(contrast_labels)]
            if len(labels) == j:
                return labels

        treatment_names = getattr(estimate, "treatment", None)
        if treatment_names is not None:
            labels = _labels_from_treatments([str(name) for name in list(treatment_names)], j)
            if labels is not None:
                return labels

    fitted_names = getattr(model, "_fit_treatment_names_", None)
    if fitted_names is not None:
        labels = _labels_from_treatments(list(fitted_names), j)
        if labels is not None:
            return labels

    if data is not None:
        labels = _labels_from_treatments([str(name) for name in list(data.treatment_names)], j)
        if labels is not None:
            return labels

    if model is not None:
        model_data = getattr(model, "data", getattr(model, "data_contracts", None))
        if _is_one_hot_data(model_data):
            labels = _labels_from_treatments([str(name) for name in list(model_data.treatment_names)], j)
            if labels is not None:
                return labels

    return [f"contrast_{idx + 1}" for idx in range(j)]


def _finalize_theta_se_ci(
    *,
    theta_raw: Any,
    se_raw: Any,
    ci_raw: Any,
    alpha: float,
    original_alpha: float | None = None,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[Tuple[float, float], np.ndarray]]:
    theta_arr = _to_1d_float(theta_raw, name="theta")
    j = theta_arr.size
    if se_raw is not None:
        se_arr = _broadcast_to_length(se_raw, j, name="se")
    elif ci_raw is not None:
        original_alpha = alpha if original_alpha is None else float(original_alpha)
        if not 0.0 < original_alpha < 1.0:
            raise ValueError("The original estimate alpha must be in (0, 1).")
        z_original = norm.ppf(1.0 - original_alpha / 2.0)
        ci_arr = _ci_to_2d(ci_raw, j)
        se_arr = (ci_arr[:, 1] - ci_arr[:, 0]) / (2.0 * z_original)
    else:
        raise ValueError("A standard error or confidence interval is required for sensitivity inference.")
    if not np.isfinite(theta_arr).all() or not np.isfinite(se_arr).all() or np.any(se_arr < 0):
        raise ValueError("Effects and standard errors must be finite, and standard errors non-negative.")
    ci_arr = _build_sampling_ci(theta_arr, se_arr, alpha=alpha)

    return (
        _maybe_squeeze_scalar(theta_arr, j=j),
        _maybe_squeeze_scalar(se_arr, j=j),
        _maybe_squeeze_scalar(ci_arr, j=j),
    )


def _pull_theta_se_ci(
    effect_estimation: Any,
    alpha: float,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[Tuple[float, float], np.ndarray]]:
    if _is_estimate_like(effect_estimation):
        theta_raw = getattr(effect_estimation, "value", 0.0)
        theta_arr = _to_1d_float(theta_raw, name="value")
        j = theta_arr.size

        ci_low = getattr(effect_estimation, "ci_lower_absolute", None)
        ci_high = getattr(effect_estimation, "ci_upper_absolute", None)
        ci_raw = None
        if ci_low is not None and ci_high is not None:
            ci_raw = _stack_ci_bounds(ci_low, ci_high, j=j)

        options = getattr(effect_estimation, "model_options", {}) or {}
        se_raw = options.get("std_error") if isinstance(options, dict) else None

        return _finalize_theta_se_ci(theta_raw=theta_arr, se_raw=se_raw, ci_raw=ci_raw, alpha=alpha,
                                     original_alpha=getattr(effect_estimation, "alpha", None))

    if isinstance(effect_estimation, dict):
        model = effect_estimation.get("model")
        theta_raw = effect_estimation.get("coefficient")
        se_raw = effect_estimation.get("std_error")
        ci_raw = effect_estimation.get("confidence_interval")

        if theta_raw is None and model is not None and hasattr(model, "coef_"):
            theta_raw = getattr(model, "coef_")
        if se_raw is None and model is not None and hasattr(model, "se_"):
            se_raw = getattr(model, "se_")
        if se_raw is None:
            options = effect_estimation.get("model_options", {})
            if isinstance(options, dict):
                se_raw = options.get("std_error")
        if ci_raw is None and se_raw is None and model is not None:
            ci_raw = _extract_model_ci(model, alpha=alpha)

        if theta_raw is None:
            raise ValueError("An effect estimate is required for sensitivity inference.")

        return _finalize_theta_se_ci(theta_raw=theta_raw, se_raw=se_raw, ci_raw=ci_raw, alpha=alpha,
                                     original_alpha=effect_estimation.get("alpha"))

    if _is_model_like(effect_estimation):
        model = effect_estimation
        theta_raw = getattr(model, "coef_", 0.0)
        se_raw = getattr(model, "se_", 0.0)
        return _finalize_theta_se_ci(theta_raw=theta_raw, se_raw=se_raw, ci_raw=None, alpha=alpha)

    return 0.0, 0.0, (0.0, 0.0)


def _validate_model_snapshot(estimate, model):
    """Check that a model can supply missing moments for this saved estimate."""
    diag = estimate.diagnostic_data
    saved_fingerprint = getattr(diag, "sample_fingerprint", None)
    if saved_fingerprint is not None and saved_fingerprint != model._diagnostic_sample_fingerprint():
        raise ValueError("The supplied estimate does not match the fitted long-model sample.")
    if estimate.estimand != model.score or not np.array_equal(estimate.value, model.coef_):
        raise ValueError("The supplied estimate does not match the fitted long-model state.")
    for name, current in (("m_hat", model.m_hat_), ("psi", model.psi_)):
        saved = getattr(diag, name, None)
        if saved is not None and saved is not current and not np.array_equal(saved, current):
            raise ValueError("The supplied diagnostics do not match the fitted long-model state.")
    saved_se = estimate.model_options.get("std_error")
    if saved_se is not None and not np.array_equal(saved_se, model.se_):
        raise ValueError("The supplied standard errors do not match the fitted model state.")


def _extract_sensitivity_elements(diag: Any, model: Any, *, theta=None, estimate=None) -> Optional[Dict[str, Any]]:
    if diag is not None:
        get = diag.get if isinstance(diag, dict) else lambda key: getattr(diag, key, None)
        saved = {key: get(key) for key in ("sigma2", "nu2", "psi_sigma2", "psi_nu2", "psi")}
        if all(value is not None for value in saved.values()):
            return saved
        if theta is not None and all(get(key) is not None for key in ("y", "d", "g_hat", "m_hat")):
            score = get("score") or getattr(estimate, "estimand", "ATE")
            normalize = get("normalize_ipw")
            if normalize is None:
                normalize = (getattr(estimate, "model_options", {}) or {}).get("normalize_ipw", False)
            return core.compute_multi_sensitivity_elements(
                y=get("y"), d=get("d"), g_hat=get("g_hat"), m_hat=get("m_hat"),
                psi=get("psi"), theta=theta, score=str(score).upper(), normalize_ipw=bool(normalize),
            )
    if model is not None and hasattr(model, "_sensitivity_element_est"):
        if estimate is not None:
            model = getattr(model, "_one_hot_model", None) or model
            _validate_model_snapshot(estimate, model)
        return model._sensitivity_element_est()
    if diag is not None and saved["sigma2"] is not None and saved["nu2"] is not None:
        return saved

    return None


def _ensure_2d(a: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D; got shape {arr.shape}.")
    return arr


def _compute_sensitivity_bias_unified(
    sigma2: Union[float, np.ndarray],
    nu2: Union[float, np.ndarray],
    psi_sigma2: np.ndarray,
    psi_nu2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    sigma2_f = float(np.asarray(sigma2).reshape(()))
    psi_sigma2_arr = np.asarray(psi_sigma2, dtype=float).reshape(-1)
    n = psi_sigma2_arr.shape[0]

    nu2_arr = np.atleast_1d(np.asarray(nu2, dtype=float).reshape(-1))
    j = nu2_arr.size

    if sigma2_f <= 0.0:
        return np.zeros(j, dtype=float), np.zeros((n, j), dtype=float)

    psi_sigma2_arr = psi_sigma2_arr - float(np.mean(psi_sigma2_arr))
    psi_nu2_arr = np.asarray(psi_nu2, dtype=float)
    if psi_nu2_arr.ndim == 1:
        psi_nu2_arr = psi_nu2_arr.reshape(-1, 1)
    if psi_nu2_arr.shape != (n, j):
        raise ValueError(f"psi_nu2 must have shape ({n}, {j}), got {psi_nu2_arr.shape}.")
    psi_nu2_arr = psi_nu2_arr - psi_nu2_arr.mean(axis=0, keepdims=True)

    product = np.maximum(sigma2_f * nu2_arr, 0.0)
    max_bias = np.sqrt(product)

    psi_max_bias = np.zeros((n, j), dtype=float)
    for idx in range(j):
        if nu2_arr[idx] <= 0.0 or max_bias[idx] <= _ESSENTIALLY_ZERO:
            continue
        denom = 2.0 * max_bias[idx]
        psi_max_bias[:, idx] = (
            sigma2_f * psi_nu2_arr[:, idx] + nu2_arr[idx] * psi_sigma2_arr
        ) / denom

    return max_bias, psi_max_bias


def compute_sensitivity_bias(
    sigma2: Union[float, np.ndarray],
    nu2: Union[float, np.ndarray],
    psi_sigma2: np.ndarray,
    psi_nu2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    return _compute_sensitivity_bias_unified(sigma2, nu2, psi_sigma2, psi_nu2)


def compute_sensitivity_bias_local(
    sigma2: Union[float, np.ndarray],
    nu2: Union[float, np.ndarray],
    psi_sigma2: np.ndarray,
    psi_nu2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    return _compute_sensitivity_bias_unified(sigma2, nu2, psi_sigma2, psi_nu2)


def combine_nu2(
    m_alpha: np.ndarray,
    rr: np.ndarray,
    cf_y: float,
    cf_d: Union[float, np.ndarray],
    rho: Union[float, np.ndarray],
    use_signed_rr: bool = False,
) -> Tuple[Union[float, np.ndarray], np.ndarray]:
    if use_signed_rr:
        raise ValueError("use_signed_rr=True is unsupported: the quadratic construction is not a valid sensitivity bound.")
    cf_y = float(cf_y)
    _bias_factor(cf_y, 0.0)

    m_alpha_arr = _ensure_2d(m_alpha, name="m_alpha")
    rr_arr = _ensure_2d(rr, name="rr")
    if m_alpha_arr.shape != rr_arr.shape:
        raise ValueError(
            "m_alpha and rr must have the same shape (n, K-1). "
            f"Got {m_alpha_arr.shape} and {rr_arr.shape}."
        )
    j = m_alpha_arr.shape[1]

    cf_d_arr = _broadcast_to_length(cf_d, j, name="cf_d")
    rho_arr = _broadcast_to_length(rho, j, name="rho")
    rho_arr = np.clip(rho_arr, -1.0, 1.0)
    _bias_factor(cf_y, cf_d_arr)

    # The treatment sensitivity parameter enters on the odds scale.
    k_d = cf_d_arr / (1.0 - cf_d_arr)
    a = np.sqrt(2.0 * np.maximum(m_alpha_arr, 0.0))
    b = np.abs(rr_arr)

    cross_scale = np.sqrt(cf_y * k_d)
    base = (a * a) * cf_y + (b * b) * k_d[None, :] + 2.0 * rho_arr[None, :] * cross_scale[None, :] * a * b
    base = np.maximum(base, 0.0)

    nu2 = base.mean(axis=0)
    psi_nu2 = base - nu2[None, :]
    if nu2.size == 1:
        return float(nu2[0]), psi_nu2.reshape(-1)
    return nu2, psi_nu2


def _combine_nu2_local(
    m_alpha: np.ndarray,
    rr: np.ndarray,
    cf_y: float,
    cf_d: Union[float, np.ndarray],
    rho: Union[float, np.ndarray],
    _unused: Any = None,
    use_signed_rr: bool = False,
) -> Tuple[Union[float, np.ndarray], np.ndarray]:
    return combine_nu2(m_alpha, rr, cf_y, cf_d, rho, use_signed_rr=use_signed_rr)


def pulltheta_se_ci(
    effect_estimation: Any,
    alpha: float,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[Tuple[float, float], np.ndarray]]:
    return _pull_theta_se_ci(effect_estimation, alpha=alpha)


def _contrast_context(elements, i, n_contrasts, theta, se, alpha):
    """Build scalar sensitivity moments from a view of one contrast's influence functions."""
    scalar = {"sigma2": elements["sigma2"], "psi_sigma2": elements["psi_sigma2"],
              "nu2": _broadcast_to_length(elements["nu2"], n_contrasts, name="nu2")[i]}
    for key in ("psi", "psi_nu2"):
        values = _ensure_2d(elements[key], name=key)
        if values.shape[1] != n_contrasts:
            raise ValueError(f"{key} must have {n_contrasts} contrast columns.")
        scalar[key] = values[:, i]
    return core.prepare_sensitivity_context(theta=theta, se=se, alpha=alpha, elements=scalar)


def compute_bias_aware_ci(
    effect_estimation: Dict[str, Any] | Any,
    _=None,
    cf_y: Optional[float] = None,
    cf_d: Optional[Union[float, np.ndarray]] = None,
    rho: Union[float, np.ndarray] = 1.0,
    H0: float = 0.0,
    alpha: float = 0.05,
    use_signed_rr: bool = False,
    *,
    r2_y: Optional[float] = None,
    r2_d: Optional[Union[float, np.ndarray]] = None,
) -> Dict[str, Any]:
    if use_signed_rr:
        raise ValueError("use_signed_rr=True is unsupported: the quadratic construction is not a valid sensitivity bound.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    cf_y, cf_d = _resolve_strength_aliases(cf_y=cf_y, cf_d=cf_d, r2_y=r2_y, r2_d=r2_d, default=0.0)
    cf_y = float(cf_y)
    _bias_factor(cf_y, 0.0)

    ctx = _resolve_input_context(effect_estimation, context=_)
    model = ctx["model"]
    estimate = ctx["estimate"]
    data = ctx["data"]
    diag = ctx["diag"]
    if isinstance(_, (CausalData, MultiCausalData)):
        if not _is_one_hot_data(_):
            raise TypeError("One-hot sensitivity requires data with one-hot treatment columns.")
        if model is not None:
            _one_hot.check_model_sample(_, model)

    if isinstance(effect_estimation, dict):
        has_legacy_stats = any(
            key in effect_estimation for key in ("coefficient", "std_error", "confidence_interval")
        )
        if model is None and estimate is None and not has_legacy_stats:
            raise TypeError(
                "effect_estimation must provide one of: "
                "`model`, `estimate`, or legacy coefficient/std_error fields."
            )
    elif not (_is_estimate_like(effect_estimation) or _is_model_like(effect_estimation)):
        raise TypeError(
            "effect_estimation must be a dict, MultiCausalEstimate-like object, "
            "or a fitted model exposing coef_/se_."
        )

    if isinstance(estimate, MultiCausalEstimate) and data is not None:
        _one_hot.validate_one_hot_data(data, estimate)
    else:
        _validate_estimate_data_alignment(estimate=estimate, data=data)

    # A snapshot owns both its effect and its diagnostics, even after re-estimation.
    source_for_pull = estimate if estimate is not None else effect_estimation
    theta, se, sampling_ci = _pull_theta_se_ci(source_for_pull, alpha=alpha)
    theta_arr = _to_1d_float(theta, name="theta")
    j = theta_arr.size
    se_arr = _broadcast_to_length(se, j, name="se")
    sampling_ci_2d = _ci_to_2d(sampling_ci, j)
    cf_d_arr = _broadcast_to_length(cf_d, j, name="cf_d")
    rho_arr = _broadcast_to_length(rho, j, name="rho")
    if not np.isfinite(rho_arr).all() or np.any(np.abs(rho_arr) > 1):
        raise ValueError("rho must be finite and in [-1, 1].")
    if not np.isfinite(H0):
        raise ValueError("H0 must be finite.")
    bias_factor_arr = _broadcast_to_length(_bias_factor(cf_y, cf_d_arr), j, name="bias_factor")

    if data is not None:
        expected = len(data.treatment_names) - 1
        if expected != j:
            raise ValueError(
                "Number of effects does not match the one-hot treatment columns: "
                f"expected {expected}, got {j}."
            )

    if estimate is not None:
        treatment_names_est = getattr(estimate, "treatment", None)
        if treatment_names_est is not None:
            expected = len(list(treatment_names_est)) - 1
            if expected > 0 and expected != j:
                raise ValueError(
                    "Number of effects does not match MultiCausalEstimate treatment contrasts: "
                    f"expected {expected}, got {j}."
                )

    contrast_labels = _infer_contrast_labels(estimate=estimate, model=model, data=data, j=j)

    elems = _extract_sensitivity_elements(diag, model, theta=theta_arr, estimate=estimate)
    z = float(norm.ppf(1 - alpha / 2.0))

    sigma2 = np.nan
    nu2 = np.full(j, np.nan, dtype=float)
    max_bias_base = np.full(j, np.nan)
    max_bias = np.where(bias_factor_arr == 0, 0.0, np.nan)
    bound_width = np.zeros(j, dtype=float)
    rv = np.full(j, np.nan, dtype=float)
    rva = np.full(j, np.nan, dtype=float)

    if elems is not None:
        sigma2 = float(np.asarray(elems["sigma2"]).reshape(()))
        nu2 = _broadcast_to_length(elems["nu2"], j, name="nu2")
        if not np.isfinite(sigma2) or sigma2 < 0 or not np.isfinite(nu2).all() or (nu2 <= 0).any():
            raise ValueError("sigma2 must be finite and non-negative, and nu2 must be finite and positive.")
        max_bias_base = np.sqrt(sigma2) * np.sqrt(nu2)
        max_bias = max_bias_base * bias_factor_arr
        bound_width = np.abs(rho_arr) * max_bias
        rv_scale = np.abs(rho_arr) * max_bias_base
        delta_theta = np.abs(theta_arr - float(H0))
        rv = _robustness_value(delta_theta, rv_scale)
    has_influence = elems is not None and all(elems.get(key) is not None for key in ("psi", "psi_sigma2", "psi_nu2"))
    if not has_influence and np.any((rho_arr != 0) & (bias_factor_arr != 0)):
        raise ValueError("Sensitivity inference requires moments and row influence functions or saved nuisance predictions.")
    rv[theta_arr == H0] = 0.0
    rva[np.abs(theta_arr - H0) <= z * se_arr] = 0.0

    theta_lower = theta_arr - bound_width
    theta_upper = theta_arr + bound_width
    theta_bounds = np.column_stack([theta_lower, theta_upper])

    bias_aware_ci = np.column_stack([theta_lower - z * se_arr, theta_upper + z * se_arr])
    if has_influence:
        for i in range(j):
            ctx_i = _contrast_context(elems, i, j, theta_arr[i], se_arr[i], alpha)
            pointwise = core.evaluate_sensitivity(ctx_i, cf_y=cf_y, cf_d=cf_d_arr[i],
                                                 rho=rho_arr[i], H0=H0)
            bias_aware_ci[i] = pointwise["bias_aware_ci"]
            rv[i], rva[i] = pointwise["rv"], pointwise["rva"]

    out: Dict[str, Any] = {
        "theta": theta_arr,
        "se": se_arr,
        "alpha": float(alpha),
        "z": float(z),
        "H0": float(H0),
        "sampling_ci": sampling_ci_2d,
        "theta_bounds_cofounding": theta_bounds,
        "bias_aware_ci": bias_aware_ci,
        "max_bias_base": max_bias_base,
        "max_bias": max_bias,
        "bound_width": bound_width,
        "sigma2": float(sigma2),
        "nu2": nu2,
        "rv": rv,
        "rva": rva,
        "contrast_labels": contrast_labels,
        "params": {
            "cf_y": float(cf_y),
            "cf_d": _maybe_squeeze_scalar(cf_d_arr, j=j),
            "rho": _maybe_squeeze_scalar(rho_arr, j=j),
            "use_signed_rr": False,
        },
    }
    return _squeeze_result_if_scalar(out, j=j)


def _labels_from_result(res: Dict[str, Any], j: int) -> List[str]:
    labels = res.get("contrast_labels")
    if isinstance(labels, str):
        labels = [labels]
    if isinstance(labels, (list, tuple, np.ndarray)):
        labels_list = [str(label) for label in list(labels)]
        if len(labels_list) == j:
            return labels_list
    return [f"contrast_{idx + 1}" for idx in range(j)]


def _summary_dataframe_from_result(res: Dict[str, Any]) -> pd.DataFrame:
    """Build a simple two-column sensitivity summary."""
    def _round_value(value: Any) -> Any:
        if isinstance(value, list):
            return [round(float(item), 4) if pd.notna(item) else None for item in value]
        if pd.isna(value):
            return np.nan
        return round(float(value), 4)

    theta_arr = _to_1d_float(res.get("theta", 0.0), name="theta")
    j = theta_arr.size
    se_arr = _broadcast_to_length(res.get("se", 0.0), j, name="se")
    max_bias_arr = _broadcast_to_length(res.get("max_bias", 0.0), j, name="max_bias")
    max_bias_base_arr = _broadcast_to_length(res.get("max_bias_base", np.nan), j, name="max_bias_base")
    bound_width_arr = _broadcast_to_length(
        res.get("bound_width", max_bias_arr), j, name="bound_width"
    )
    nu2_arr = _broadcast_to_length(res.get("nu2", np.nan), j, name="nu2")
    rv_arr = _broadcast_to_length(res.get("rv", np.nan), j, name="rv")
    rva_arr = _broadcast_to_length(res.get("rva", np.nan), j, name="rva")

    sampling_ci = _ci_to_2d(res.get("sampling_ci", (0.0, 0.0)), j)
    theta_bounds = _ci_to_2d(res.get("theta_bounds_cofounding", (0.0, 0.0)), j)
    bias_aware_ci = _ci_to_2d(res.get("bias_aware_ci", (0.0, 0.0)), j)
    labels = _labels_from_result(res, j)
    rows: list[dict[str, Any]] = []
    for idx, row_label in enumerate(labels):
        prefix = f"{row_label} | "
        rows.extend(
            [
                {"statistics": f"{prefix}bias_aware_ci", "value": _round_value([bias_aware_ci[idx, 0], bias_aware_ci[idx, 1]])},
                {"statistics": f"{prefix}theta", "value": _round_value([theta_bounds[idx, 0], theta_arr[idx], theta_bounds[idx, 1]])},
                {"statistics": f"{prefix}sampling_ci", "value": _round_value([sampling_ci[idx, 0], sampling_ci[idx, 1]])},
                {"statistics": f"{prefix}rv", "value": _round_value(rv_arr[idx])},
                {"statistics": f"{prefix}rva", "value": _round_value(rva_arr[idx])},
                {"statistics": f"{prefix}se", "value": _round_value(se_arr[idx])},
                {"statistics": f"{prefix}max_bias", "value": _round_value(max_bias_arr[idx])},
                {"statistics": f"{prefix}max_bias_base", "value": _round_value(max_bias_base_arr[idx])},
                {"statistics": f"{prefix}bound_width", "value": _round_value(bound_width_arr[idx])},
                {"statistics": f"{prefix}sigma2", "value": _round_value(float(res.get("sigma2", np.nan)))},
                {"statistics": f"{prefix}nu2", "value": _round_value(nu2_arr[idx])},
            ]
        )

    return pd.DataFrame(rows, columns=["statistics", "value"])


def _format_summary_table(df: pd.DataFrame) -> str:
    """Render summary tables while formatting floats inside scalar/list values."""
    display_df = df.copy().astype(object)

    def _fmt(value: Any) -> Any:
        if isinstance(value, list):
            return [round(float(item), 6) if pd.notna(item) else None for item in value]
        if pd.isna(value):
            return ""
        if isinstance(value, (int, float, np.floating)):
            return f"{float(value):.6f}"
        return value

    for col in display_df.columns:
        display_df[col] = display_df[col].map(_fmt)
    return display_df.to_string()


def _wrap_sensitivity_result(res: Dict[str, Any]) -> SensitivityAnalysisResult:
    """Attach rich summary behavior to a dict-compatible multi-treatment result."""
    return SensitivityAnalysisResult(
        res,
        summary_builder=_summary_dataframe_from_result,
        text_summary_builder=format_bias_aware_summary,
    )


def format_bias_aware_summary(res: Dict[str, Any], label: str | None = None) -> str:
    params = res.get("params", {})
    summary_df = _summary_dataframe_from_result(res)

    lines = []
    lines.append("================== Bias-aware Interval ==================")
    lines.append("")
    lines.append("------------------ Scenario          ------------------")
    if label is not None:
        lines.append(f"Label: {label}")
    lines.append(f"Significance Level: alpha={res.get('alpha', 0.05)}")
    lines.append(f"Null Hypothesis: H0={res.get('H0', 0.0)}")
    lines.append(
        "Sensitivity parameters: "
        f"cf_y={params.get('cf_y', 0.0)}; "
        f"cf_d={params.get('cf_d', 0.0)}, "
        f"rho={params.get('rho', 0.0)}, "
        f"use_signed_rr={params.get('use_signed_rr', False)}"
    )
    lines.append("")
    lines.append(_format_summary_table(summary_df))
    return "\n".join(lines)


def get_sensitivity_summary(
    effect_estimation: Dict[str, Any] | Any,
    _=None,
    label: Optional[str] = None,
) -> Optional[str]:
    if isinstance(effect_estimation, SensitivityAnalysisResult):
        return effect_estimation.text_summary()

    ctx = _resolve_input_context(effect_estimation, context=_)
    estimate = ctx["estimate"]
    model = ctx["model"]
    data = ctx["data"]
    diag = ctx["diag"]

    res = None
    if isinstance(effect_estimation, dict):
        res = effect_estimation.get("bias_aware", None)

    if not isinstance(res, dict) or not res:
        if isinstance(diag, dict):
            res = diag.get("sensitivity_analysis")
        elif diag is not None:
            res = getattr(diag, "sensitivity_analysis", None)

    if estimate is None and (not isinstance(res, dict) or not res):
        res = getattr(model, "sensitivity_result", None)
    if not isinstance(res, dict) or not res:
        alpha_fallback = getattr(estimate, "alpha", getattr(model, "_estimate_alpha_", None))
        if alpha_fallback is None and isinstance(effect_estimation, dict):
            alpha_fallback = effect_estimation.get("alpha", None)
        try:
            alpha_fallback = float(alpha_fallback)
        except (TypeError, ValueError):
            alpha_fallback = 0.05
        if not (0.0 < alpha_fallback < 1.0):
            alpha_fallback = 0.05

        source_for_pull = estimate if estimate is not None else effect_estimation
        theta, se, sampling_ci = _pull_theta_se_ci(source_for_pull, alpha=alpha_fallback)
        theta_arr = _to_1d_float(theta, name="theta")
        j = theta_arr.size
        se_arr = _broadcast_to_length(se, j, name="se")
        sampling_ci_2d = _ci_to_2d(sampling_ci, j)
        z = float(norm.ppf(1 - alpha_fallback / 2.0))
        contrast_labels = _infer_contrast_labels(estimate=estimate, model=model, data=data, j=j)

        fallback = {
            "theta": theta_arr,
            "se": se_arr,
            "alpha": float(alpha_fallback),
            "z": z,
            "H0": 0.0,
            "sampling_ci": sampling_ci_2d,
            "theta_bounds_cofounding": np.column_stack([theta_arr, theta_arr]),
            "bias_aware_ci": _build_sampling_ci(theta_arr, se_arr, alpha=alpha_fallback),
            "max_bias_base": np.zeros(j, dtype=float),
            "max_bias": np.zeros(j, dtype=float),
            "bound_width": np.zeros(j, dtype=float),
            "sigma2": np.nan,
            "nu2": np.full(j, np.nan, dtype=float),
            "rv": np.full(j, np.nan, dtype=float),
            "rva": np.full(j, np.nan, dtype=float),
            "contrast_labels": contrast_labels,
            "params": {"cf_y": 0.0, "cf_d": 0.0, "rho": 0.0, "use_signed_rr": False},
        }
        res = _squeeze_result_if_scalar(fallback, j=j)

    return format_bias_aware_summary(res, label=label)


@dataclass
class _BenchmarkContext:
    model: Any
    data: CausalData | MultiCausalData
    confounders: list[str]
    labels: list[str]
    elements: dict[str, Any]
    estimate_args: dict[str, Any]
    folds: np.ndarray | None


def _benchmark_context(effect, data, fit_args):
    ctx = _resolve_input_context(effect)
    estimate, model, diag = ctx["estimate"], ctx["model"], ctx["diag"]
    if model is None:
        model = getattr(diag, "_model", None)
    if model is None or not _is_model_like(model):
        raise TypeError("Sensitivity benchmarking requires a fitted model or its estimate with diagnostics.")
    model = getattr(model, "_one_hot_model", None) or model
    data = model.data if data is None else data
    _one_hot.check_model_sample(data, model)
    if isinstance(estimate, MultiCausalEstimate):
        _one_hot.validate_one_hot_data(data, estimate)
        _validate_model_snapshot(estimate, model)
    if fit_args is not None and not isinstance(fit_args, dict):
        raise TypeError("fit_args must be a dict.")
    args = dict(fit_args or {})
    if "store_diagnostics" in args:
        args["diagnostic_data"] = args.pop("store_diagnostics")
    score = str(args.get("score", model.score)).upper()
    if score != model.score:
        raise ValueError("Benchmark score must match the fitted long-model estimand.")
    args["score"] = score
    args.setdefault("diagnostic_data", False)
    folds, issue = benchmark._resolve_benchmark_fold_assignments(model, full_sample_size=len(data.df))
    if issue is not None:
        raise ValueError(issue)
    labels = [f"{arm} vs {data.control_treatment}" for arm in data.treatment_names[1:]]
    elements = _extract_sensitivity_elements(diag, model, theta=model.coef_)
    elements = {key: elements[key] for key in ("sigma2", "nu2", "psi", "psi_sigma2", "psi_nu2")}
    return _BenchmarkContext(model, data, list(data.confounders), labels, elements, args, folds)


def _refit_group(ctx, group):
    from causalis.scenarios.unconfoundedness._multi_irm import MultiTreatmentIRM

    model, data = ctx.model, ctx.data
    short_data = CausalData(
        df=data.df, outcome=data.outcome_name, user_id=data.user_id_name,
        treatment_names=data.treatment_names, control_treatment=data.control_treatment,
        confounders=[name for name in ctx.confounders if name not in group],
    )
    short = MultiTreatmentIRM(
        data=short_data, ml_g=model.ml_g, ml_m=model.ml_m, n_folds=model.n_folds,
        n_rep=model.n_rep, normalize_ipw=model.normalize_ipw, trimming_rule=model.trimming_rule,
        trimming_threshold=model.trimming_threshold, random_state=model.random_state, n_jobs=model.n_jobs,
        store_diagnostics=bool(ctx.estimate_args["diagnostic_data"]),
    )
    short._fixed_fold_assignments_ = ctx.folds
    estimate = short.fit().estimate(**ctx.estimate_args)
    elements = _extract_sensitivity_elements(estimate.diagnostic_data, short, theta=short.coef_)
    return _benchmark_table(ctx, short.coef_, elements)


def _benchmark_table(ctx, theta_short, short_elements, issue=None):
    rows = []
    for i, theta_long in enumerate(ctx.model.coef_):
        calibration = benchmark._calibrate_benchmark_gain_statistics(
            theta_long=float(theta_long), theta_short=float(theta_short[i]),
            sigma2_long=float(ctx.elements["sigma2"]), sigma2_short=float(short_elements["sigma2"]),
            nu2_long=float(ctx.elements["nu2"][i]), nu2_short=float(short_elements["nu2"][i]),
            element_issue=issue,
        )
        calibration.update(theta_long=theta_long, theta_short=theta_short[i], delta=theta_long - theta_short[i])
        rows.append(calibration)
    out = pd.DataFrame(rows, index=ctx.labels)
    lead = ["cf_y", "cf_d", "rho", "theta_long", "theta_short", "delta", "r2_y", "r2_d", "gain_y", "gain_d"]
    return out[lead + [c for c in out.columns if c not in lead]]


def benchmark_refits(effect, data, requested, fit_args, *, grouped):
    ctx = _benchmark_context(effect, data, fit_args)
    if not grouped and isinstance(requested, str) and requested == "all":
        requested = ctx.confounders
    if not isinstance(requested, list):
        raise TypeError("benchmarking_set must be a list of confounder names.")
    if not requested:
        raise ValueError("benchmarking_set must not be empty.")
    if grouped:
        group = benchmark._validate_benchmark_group(ctx, requested)
        return _refit_group(ctx, group)
    if not all(isinstance(name, str) for name in requested):
        raise TypeError("benchmarking_set must contain only strings.")
    groups = [benchmark._validate_benchmark_group(ctx, [name]) for name in dict.fromkeys(requested)]
    return pd.concat([_refit_group(ctx, group) for group in groups],
                     keys=[group[0] for group in groups], names=["benchmark_confounder", "contrast"])


def sensitivity_benchmark(effect_estimation, data=None, benchmarking_set=None, fit_args=None):
    """Support the original joint benchmark and the explicit-data form."""
    from .sensitivity import sensitivity_benchmark as benchmark_public
    return benchmark_public(effect_estimation, data, benchmarking_set, fit_args)


def sensitivity_analysis(
    effect_estimation: Dict[str, Any] | Any,
    _=None,
    cf_y: Optional[float] = None,
    cf_d: Optional[Union[float, np.ndarray]] = None,
    rho: Union[float, np.ndarray] = 1.0,
    H0: float = 0.0,
    alpha: float = 0.05,
    use_signed_rr: bool = False,
    *,
    r2_y: Optional[float] = None,
    r2_d: Optional[Union[float, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Bias-aware sensitivity analysis per contrast (Chernozhukov et al., 2022).

    ``cf_y`` is R^2_{Y-g_s ~ g-g_s} and ``cf_d`` is 1 - R^2_{alpha ~ alpha_s}
    (scalar or one value per contrast), both in [0, 1). ``r2_y``/``r2_d`` are
    deprecated aliases used as-is. Missing strengths default to 0.
    """
    cf_y, cf_d = _resolve_strength_aliases(cf_y=cf_y, cf_d=cf_d, r2_y=r2_y, r2_d=r2_d, default=0.0)

    raw_res = compute_bias_aware_ci(
        effect_estimation,
        _=_,
        cf_y=cf_y,
        cf_d=cf_d,
        rho=rho,
        H0=H0,
        alpha=alpha,
        use_signed_rr=use_signed_rr,
    )
    res = _wrap_sensitivity_result(raw_res)

    ctx = _resolve_input_context(effect_estimation, context=_)
    diag = ctx["diag"]

    if isinstance(effect_estimation, dict):
        effect_estimation["bias_aware"] = res
    elif ctx["estimate"] is None and ctx["model"] is effect_estimation:
        model = getattr(effect_estimation, "_one_hot_model", None) or effect_estimation
        model.sensitivity_result = res
        model.sensitivity_summary = res.text_summary()

    if isinstance(diag, dict):
        diag["sensitivity_analysis"] = res
    elif diag is not None:
        try:
            diag.sensitivity_analysis = res
        except Exception:
            pass

    return res


def _run_protocol(effect, data, benchmark_groups, fit_args, policy):
    """Refit each unique omission once, then evaluate the scalar policy for each arm."""
    requested = protocol._normalize_groups(benchmark_groups)
    if requested:
        ctx = _benchmark_context(effect, data, fit_args)
        labels, theta, se = ctx.labels, ctx.model.coef_, ctx.model.se_
        groups = [(label, benchmark._validate_benchmark_group(ctx, group)) for label, group in requested]

        def refit(context, group):
            return _refit_group(context, group).rename_axis("contrast").reset_index()

        def failed(context, group, issue):
            missing = np.full(len(labels), np.nan)
            table = _benchmark_table(context, missing, {"sigma2": np.nan, "nu2": missing}, issue)
            return table.rename_axis("contrast").reset_index()

        tables = protocol._run_benchmarks(ctx, groups, refit=refit, failed=failed)
    else:
        input_ctx = _resolve_input_context(effect)
        estimate = input_ctx["estimate"]
        theta, se, _ = _pull_theta_se_ci(estimate if estimate is not None else effect, policy.alpha)
        theta, se = np.atleast_1d(theta), np.atleast_1d(se)
        labels = _infer_contrast_labels(estimate=estimate, model=input_ctx["model"], data=data, j=len(theta))
        tables = pd.DataFrame(columns=["contrast"])

    comparisons = {}
    warnings = []
    for i, label in enumerate(labels):
        issues = []
        resolved = protocol._resolve_direction(policy, float(theta[i]), issues)
        if not requested:
            report = protocol._empty_report(resolved, issues)
        else:
            issue = None
            try:
                moments = _contrast_context(ctx.elements, i, len(labels), theta[i], se[i], policy.alpha)
            except (TypeError, ValueError, RuntimeError, FloatingPointError) as exc:
                moments, issue = None, str(exc)
                issues.append(f"Sensitivity inference is invalid: {issue}.")
            table = tables.loc[tables["contrast"] == label].reset_index(drop=True)
            frames, details, _ = protocol._evaluate_benchmarks(table, moments, resolved, issue, issues)
            decision = protocol._make_decision(frames, table, resolved, issue)
            report = dict(
                status=decision.status,
                passed=decision.passed,
                limited_margin=decision.limited_margin,
                **resolved.metadata(),
                benchmarks=table,
                **frames,
                scenarios=pd.concat(frames.values(), ignore_index=True),
                details=details,
                boundary_benchmarks=decision.boundary_benchmarks,
                warnings=issues,
                summary=reporting.format_protocol_summary(decision, resolved),
            )
        comparisons[label] = report
        warnings.extend(f"{label}: {message}" for message in issues)

    passed = all(report["passed"] for report in comparisons.values())
    status = "PASS" if passed else "FAIL"
    combined = {}
    for kind in ("primary", "stress", "adversarial", "scenarios"):
        frames = [report[kind].assign(contrast=label, direction=report["direction"])
                  for label, report in comparisons.items()]
        combined[kind] = pd.concat(frames, ignore_index=True)
    if requested and getattr(ctx.model, "n_rep", None) == 1:
        warnings.append(protocol._REPEATED_FIT_WARNING)
    summary = [f"{status} across {len(labels)} pointwise treatment contrasts."]
    summary.extend(f"{label} — {report['summary']}" for label, report in comparisons.items())
    return dict(
        status=status,
        passed=passed,
        **policy.metadata(),
        inference="pointwise",
        by_comparison=comparisons,
        benchmarks=tables,
        **combined,
        details={label: report["details"] for label, report in comparisons.items()},
        limited_margin=passed and any(report["limited_margin"] for report in comparisons.values()),
        boundary_benchmarks=protocol._boundary_benchmarks(tables),
        warnings=warnings,
        summary="\n".join(summary),
    )


def _interpret(result):
    theta = np.atleast_1d(result["theta"])
    comparisons = {}
    for i, label in enumerate(_labels_from_result(result, len(theta))):
        scalar = dict(result)
        for key in ("theta", "se", "nu2", "rv", "rva", "bound_width", "max_bias", "max_bias_base"):
            scalar[key] = np.atleast_1d(result[key])[i]
        for key in ("sampling_ci", "theta_bounds_cofounding", "bias_aware_ci"):
            scalar[key] = np.atleast_2d(result[key])[i]
        scalar["contrast_labels"] = label
        scalar["params"] = dict(result["params"])
        for key in ("cf_d", "rho"):
            scalar["params"][key] = np.atleast_1d(result["params"][key])[i]
        comparisons[label] = reporting.interpret_result(scalar)
    return {"raw": result, "by_comparison": comparisons,
            "interpretation": {label: row["interpretation"] for label, row in comparisons.items()},
            "summary": "\n".join(f"{label}: {row['summary']}" for label, row in comparisons.items())}
