"""Score diagnostics for multi-treatment unconfoundedness."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts import CausalData, MultiCausalData
from .score_validation import (
    _diagnostic_t, _fold_stability_table, _grade, _influence_tail_metrics,
    _max_shift_thresholds, _ratio_directional_derivative, _ratio_mean,
    _standardized_max_shift,
)
from causalis.scenarios.unconfoundedness._score_utils import _ipw_residual_signal
from .._one_hot import check_external_sample, fitted_arm_names, validate_one_hot_data
from causalis.scenarios.unconfoundedness._multi_utils import _trim_multiclass_propensity


def _resolve_trimming_threshold(
    trimming_threshold: Optional[float],
    diagnostic_data: Any,
    estimate: MultiCausalEstimate,
) -> float:
    if trimming_threshold is not None:
        return float(trimming_threshold)

    trim_thr = getattr(diagnostic_data, "trimming_threshold", None)
    if trim_thr is None:
        trim_thr = estimate.model_options.get("trimming_threshold", None)
    if trim_thr is None:
        trim_thr = 0.01
    return float(trim_thr)


def _resolve_normalize_ipw(score: str, diagnostic_data: Any, estimate: MultiCausalEstimate) -> bool:
    normalize_ipw = getattr(diagnostic_data, "normalize_ipw", None)
    if normalize_ipw is None:
        normalize_ipw = estimate.model_options.get("normalize_ipw", False)
    if str(score).upper() == "ATTE":
        return False
    return bool(normalize_ipw)


def _comparison_labels(treatment_names: List[str]) -> List[str]:
    baseline = str(treatment_names[0])
    return [f"{name} vs {baseline}" for name in treatment_names[1:]]


def _build_basis(x: np.ndarray, n_basis_funcs: Optional[int]) -> np.ndarray:
    n, p = x.shape
    if n_basis_funcs is None:
        n_basis_funcs = int(p + 1)
    n_covs = min(max(int(n_basis_funcs) - 1, 0), int(p))

    if n_covs <= 0:
        return np.ones((n, 1), dtype=float)

    basis = np.empty((n, n_covs + 1), dtype=float, order="F")
    basis[:, 0] = 1.0
    x_sel = x[:, :n_covs]
    np.subtract(x_sel, x_sel.mean(axis=0), out=basis[:, 1:])
    basis[:, 1:] /= np.sqrt(np.einsum("ij,ij->j", basis[:, 1:], basis[:, 1:]) / n) + 1e-8
    return basis


def _resolve_theta(value: Any, n_contrasts: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size == 1 and n_contrasts > 1:
        arr = np.repeat(arr, n_contrasts)
    if arr.size != n_contrasts:
        raise ValueError(
            f"estimate.value must have length {n_contrasts} (number of baseline contrasts), got {arr.size}."
        )
    return arr


def _score_signals(y, d, g, m, theta, score, normalize):
    """Build scores, solving the new moment when no target is supplied."""
    n, k = d.shape
    signal = np.empty((n, k - 1), dtype=float)
    psi = np.empty_like(signal)
    baseline_residual = y - g[:, 0]
    baseline = d[:, 0] / m[:, 0]
    if score == "ATE" and normalize:
        baseline /= baseline.mean()
    baseline = _ipw_residual_signal(baseline_residual, baseline, normalize_ipw=score == "ATE" and normalize)
    for j in range(1, k):
        if score == "ATE":
            weight = d[:, j] / m[:, j]
            if normalize:
                weight /= weight.mean()
            arm = _ipw_residual_signal(y - g[:, j], weight, normalize_ipw=normalize)
            signal[:, j - 1] = g[:, j] - g[:, 0] + arm - baseline
            weight = 1.0
        else:
            share = d[:, j].mean()
            signal[:, j - 1] = (d[:, j] * baseline_residual - m[:, j] * baseline) / share
            weight = d[:, j] / share
        target = signal[:, j - 1].mean() if theta is None else theta[j - 1]
        psi[:, j - 1] = signal[:, j - 1] - weight * target
    return psi, signal


def _basis_moments(basis, weights, denominator=None):
    """Evaluate derivative means and standard errors with one row vector of scratch."""
    n, width = basis.shape
    means = np.empty(width)
    se = np.empty(width)
    scratch = np.empty(n)
    for j in range(width):
        np.multiply(basis[:, j], weights, out=scratch)
        if denominator is None:
            means[j] = scratch.mean()
            scratch -= means[j]
            influence = scratch
        else:
            means[j], influence = _ratio_mean(scratch, denominator)
        se[j] = np.sqrt(np.dot(influence, influence) / ((n - 1) * n)) if n > 1 else np.nan
    return means, se, _diagnostic_t(means, se)


def _ate_arm_derivatives(basis, d, m, residual, sign, normalize):
    """Derivatives for one arm's mean with respect to its effective g and m."""
    weight = d / m
    if not normalize:
        return (
            _basis_moments(basis, sign * (1.0 - weight)),
            _basis_moments(basis, -sign * residual * weight / m),
        )

    n, width = basis.shape
    dg, dm, se_g, se_m = (np.empty(width) for _ in range(4))
    for j in range(width):
        direction = basis[:, j]
        weighted_mean, if_weighted = _ratio_mean(direction * weight, weight)
        dg[j] = sign * (direction.mean() - weighted_mean)
        if_g = direction - direction.mean() - if_weighted
        derivative, if_m = _ratio_directional_derivative(
            weight, residual, -direction * weight / m
        )
        dm[j] = sign * derivative
        se_g[j] = if_g.std(ddof=1) / np.sqrt(n)
        se_m[j] = if_m.std(ddof=1) / np.sqrt(n)
    return (dg, se_g, _diagnostic_t(dg, se_g)), (dm, se_m, _diagnostic_t(dm, se_m))


def _orthogonality_derivatives(x_basis, y, d, g, m, score, comparisons, normalize):
    blocks = []
    maxima = []
    d0, m0 = d[:, 0], m[:, 0]
    residual = y - g[:, 0]
    if score == "ATE":
        baseline_g, baseline_m = _ate_arm_derivatives(x_basis, d0, m0, residual, -1.0, normalize)
    else:
        zeros = np.zeros(x_basis.shape[1])
        zero_term = (zeros, zeros if len(y) > 1 else np.full_like(zeros, np.nan), zeros)
    for k, label in enumerate(comparisons, start=1):
        dk, mk = d[:, k], m[:, k]
        if score == "ATE":
            arm_g, arm_m = _ate_arm_derivatives(x_basis, dk, mk, y - g[:, k], 1.0, normalize)
            moments = {"gk": arm_g, "g0": baseline_g, "mk": arm_m, "m0": baseline_m}
        else:
            ratio = mk / m0
            scale = d0 * residual / m0
            moments = {
                "gk": zero_term,
                "g0": _basis_moments(x_basis, d0 * ratio - dk, dk),
                "mk": _basis_moments(x_basis, -scale, dk),
                "m0": _basis_moments(x_basis, scale * ratio, dk),
            }
        block = {"comparison": label, "basis": np.arange(x_basis.shape[1])}
        maximum = {"comparison": label}
        for name, (mean, se, t) in moments.items():
            block[f"d_{name}"], block[f"se_{name}"], block[f"t_{name}"] = mean, se, t
            maximum[f"max_|t|_{name}"] = float(np.nanmax(np.abs(t)))
        maximum["max_|t|"] = max(maximum[f"max_|t|_{name}"] for name in moments)
        blocks.append(pd.DataFrame(block))
        maxima.append(maximum)
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(maxima)


def _influence_summary(
    *,
    psi: np.ndarray,
    m: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    comparison_labels: List[str],
    row_positions: Optional[np.ndarray] = None,
    k_top: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n, j = psi.shape
    rows: List[Dict[str, Any]] = []
    top_rows: List[Dict[str, Any]] = []

    for idx in range(j):
        psi_j = psi[:, idx]

        se = float(np.std(psi_j, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        abs_psi = np.abs(psi_j)
        tail_ratio, kurt = _influence_tail_metrics(psi_j)

        rows.append(
            {
                "comparison": comparison_labels[idx],
                "se_plugin": se,
                "kurtosis": kurt,
                "p99_over_med": tail_ratio,
            }
        )

        top_idx = np.argsort(-abs_psi)[: min(int(k_top), n)]
        for i in top_idx:
            top_rows.append(
                {
                    "comparison": comparison_labels[idx],
                    "i": int(i if row_positions is None else row_positions[i]),
                    "psi": float(psi_j[i]),
                    "m_k": float(m[i, idx + 1]),
                    "residual_k": float(y[i] - g[i, idx + 1]),
                    "residual_0": float(y[i] - g[i, 0]),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(top_rows)


def _fold_stability(psi_b, folds, comparisons, theta, active_treatments, shares, *, se):
    """Describe shifts when omitting one fold from the fitted (fixed) row signals."""
    tables, rows = [], []
    constant = -np.ones(psi_b.shape[0])
    for arm, label in enumerate(comparisons):
        psi_a = constant if active_treatments is None else -active_treatments[:, arm].astype(float) / shares[arm]
        table = _fold_stability_table(psi_a, psi_b[:, arm], folds)
        table.insert(0, "comparison", label)
        table["shift"] = table["theta_minus_k"] - theta[arm]
        tables.append(table)
        shifts = table["shift"].abs()
        rows.append({
            "comparison": label,
            "max_shift": shifts.max(),
            "max_shift_standardized": _standardized_max_shift(
                shifts.to_numpy(dtype=float), table["n"].to_numpy(dtype=float), se[arm],
            ),
            # Legacy fields remain available for consumers of oos_moment_test.
            # Fold omissions overlap, so their pooled t statistics have no test interpretation.
            "oos_tstat_fold": np.nan, "oos_tstat_strict": np.nan,
            "p_value_fold": np.nan, "p_value_strict": np.nan,
        })
    fold_table = pd.concat(tables, ignore_index=True)
    return {
        "available": not fold_table.empty, "inferential_available": False,
        "fold_table": fold_table, "by_comparison": pd.DataFrame(rows),
    }


def run_score_diagnostics(
    data: Optional[CausalData | MultiCausalData],
    estimate: MultiCausalEstimate,
    *,
    trimming_threshold: Optional[float] = None,
    overlap_threshold: Optional[float] = None,
    influence_level: str = "auto",
    n_basis_funcs: Optional[int] = None,
    return_summary: bool = True,
) -> Dict[str, Any]:
    """Run score diagnostics for multi-treatment baseline contrasts.

    The fold_stability table omits each fold from the fixed fitted row signals.
    Its max_shift is the largest absolute change from their full-sample estimate.
    The max_shift flag grades the maximum across folds after dividing each
    absolute shift by ``se_plugin * sqrt(p / (1 - p))``, where ``p`` is
    the fold's share of the diagnostic sample.
    Legacy oos_moment_test statistics and p-values are unavailable because the
    pooled leave-one-fold-out residuals cancel for equal-sized ATE folds.
    """

    if data is not None:
        validate_one_hot_data(data, estimate)
    elif not isinstance(estimate, MultiCausalEstimate):
        raise TypeError("estimate must be a MultiCausalEstimate.")
    if influence_level not in {"auto", "observation", "row"}:
        raise ValueError("One-hot score diagnostics support observation-level influence only.")
    if overlap_threshold is not None:
        if trimming_threshold is not None:
            raise ValueError("Provide only one of overlap_threshold and trimming_threshold.")
        trimming_threshold = overlap_threshold

    diag = estimate.diagnostic_data
    if diag is None:
        raise ValueError(
            "Missing estimate.diagnostic_data. "
            "Call estimate(diagnostic_data=True) first."
        )

    m_raw = getattr(diag, "m_hat", None)
    d_raw = getattr(diag, "d", None)
    g_hat_raw = getattr(diag, "g_hat", None)
    if m_raw is None or g_hat_raw is None:
        raise ValueError("estimate.diagnostic_data must include `m_hat` and `g_hat`.")

    score_raw = getattr(diag, "score", None) or estimate.estimand
    score = str(score_raw).upper()
    if score not in {"ATE", "ATTE"}:
        raise ValueError(
            "Multi-treatment score diagnostics support only ATE or ATTE. "
            f"Got score={score_raw!r}."
        )

    y_raw = getattr(diag, "y", None)
    x_raw = getattr(diag, "x", None)
    if y_raw is None or d_raw is None or x_raw is None:
        if data is None:
            raise ValueError("Pass data when diagnostic_data is missing y, d, or x.")
        check_external_sample(data, estimate)
    if d_raw is None:
        d_raw = data.df[data.treatment_names].to_numpy(dtype=np.int8, copy=False)
    if y_raw is None:
        y_raw = data.df[data.outcome_name].to_numpy(dtype=float)

    if x_raw is None:
        x_raw = data.df[list(data.confounders)].to_numpy(dtype=float)

    y = np.asarray(y_raw, dtype=float).reshape(-1)
    d = np.asarray(d_raw)
    g_hat = np.asarray(g_hat_raw, dtype=float)
    m = np.asarray(m_raw, dtype=float)
    x = np.asarray(x_raw, dtype=float)

    if d.ndim != 2 or m.ndim != 2 or g_hat.ndim != 2:
        raise ValueError("`d`, `m_hat`, and `g_hat` must be 2D arrays of shape (n, K).")
    if d.shape != m.shape or d.shape != g_hat.shape:
        raise ValueError("`d`, `m_hat`, and `g_hat` must have matching shape (n, K).")
    if x.ndim != 2 or x.shape[1] != len(estimate.confounders):
        raise ValueError("Confounder matrix must be 2D with one column per fitted confounder.")

    n, k = d.shape
    if y.size != n or x.shape[0] != n:
        raise ValueError("All diagnostic arrays must share the same sample size n.")
    if k < 2:
        raise ValueError("Need at least 2 treatment columns for multi-treatment score diagnostics.")

    names = fitted_arm_names(estimate)
    if k != len(names):
        raise ValueError("Treatment names and diagnostic columns must have the same length.")
    if d.dtype not in (np.int8, np.uint8, bool):
        d = d > 0.5
    comparisons = _comparison_labels(names)
    theta = _resolve_theta(estimate.value, n_contrasts=k - 1)
    trimming_thr = _resolve_trimming_threshold(trimming_threshold, diag, estimate)
    normalize_ipw = _resolve_normalize_ipw(score, diag, estimate)
    m_diag = m
    if trimming_threshold is not None:
        raw = getattr(diag, "m_hat_raw", None)
        if raw is None:
            if trimming_thr != _resolve_trimming_threshold(None, diag, estimate):
                raise ValueError("Changing trimming_threshold requires pre-trimming diagnostic_data.m_hat_raw.")
        else:
            if np.shape(raw) != m.shape:
                raise ValueError("m_hat_raw must have the same shape as m_hat.")
            m_diag = _trim_multiclass_propensity(raw, trimming_thr)

    shares = d[:, 1:].mean(axis=0) if score == "ATTE" else None
    if shares is not None and np.any(shares <= 0.0):
        raise RuntimeError("ATTE requested but some active treatment arms have zero sample share.")
    if np.any(m_diag <= np.finfo(float).tiny):
        raise ValueError("Fitted propensities must be positive. Check trimming_threshold.")
    def fitted_signal(name):
        saved = getattr(diag, name, None)
        legacy_hajek = normalize_ipw and estimate.model_options.get("se_approx_hajek", True)
        if trimming_threshold is not None or legacy_hajek or saved is None:
            return None
        signal = np.asarray(saved, dtype=float)
        if k == 2 and signal.ndim == 1:
            signal = signal[:, None]
        return signal if signal.shape == (n, k - 1) else None

    psi = fitted_signal("psi")
    psi_b = fitted_signal("psi_b")
    used_estimator_psi = psi is not None
    folds = getattr(diag, "folds", None)
    folds_arr = None if folds is None else np.asarray(folds).reshape(-1)
    if folds_arr is not None and folds_arr.size != n:
        folds_arr = None
    if n_basis_funcs is not None:
        x = x[:, :max(int(n_basis_funcs) - 1, 0)]
    row_positions = None
    finite = np.isfinite(y)
    for matrix in (g_hat, m_diag, x, psi, psi_b):
        if matrix is not None:
            finite &= np.isfinite(matrix).all(axis=1)
    if folds_arr is not None:
        finite &= np.isfinite(folds_arr)
    if not finite.all():
        row_positions = np.flatnonzero(finite)
        if not row_positions.size:
            raise ValueError("No finite observations available for score diagnostics.")
        y, d, g_hat, m_diag, x = (values[finite] for values in (y, d, g_hat, m_diag, x))
        if psi is not None:
            psi = psi[finite]
        if psi_b is not None:
            psi_b = psi_b[finite]
        if folds_arr is not None:
            folds_arr = folds_arr[finite]
    if not d.any(axis=0).all():
        raise ValueError("Score diagnostics require retained observations in all treatment arms.")
    if psi is None or psi_b is None:
        target = None if trimming_threshold is not None else theta
        computed, computed_b = _score_signals(y, d, g_hat, m_diag, target, score, normalize_ipw)
        if psi_b is None:
            psi_b = computed_b
            shares = d[:, 1:].mean(axis=0) if score == "ATTE" else None
        if psi is None:
            psi = computed
    x_basis = _build_basis(x, n_basis_funcs)
    ortho_df, ortho_max = _orthogonality_derivatives(x_basis, y, d, g_hat, m_diag, score, comparisons, normalize_ipw)
    infl_df, top_influential = _influence_summary(
        psi=psi, m=m_diag, y=y, g=g_hat, comparison_labels=comparisons, row_positions=row_positions,
    )
    fold_reference = psi_b.mean(axis=0)
    if shares is not None:
        fold_reference /= d[:, 1:].mean(axis=0) / shares
    oos = _fold_stability(
        psi_b, folds_arr, comparisons, fold_reference,
        active_treatments=d[:, 1:] if score == "ATTE" else None, shares=shares,
        se=infl_df["se_plugin"].to_numpy(dtype=float),
    )
    oos_df = oos["by_comparison"].copy()

    comp_diag = infl_df.merge(ortho_max, on="comparison", how="left")
    comp_diag = comp_diag.merge(oos_df, on="comparison", how="left")

    thresholds = {
        "tail_ratio_warn": 10.0,
        "tail_ratio_strong": 20.0,
        "kurt_warn": 10.0,
        "kurt_strong": 30.0,
        "t_warn": 2.0,
        "t_strong": 4.0,
        **_max_shift_thresholds(oos["fold_table"]["fold"].nunique()),
    }

    def _worst_flag(flags: List[str]) -> str:
        level = {"NA": -1, "GREEN": 0, "YELLOW": 1, "RED": 2}
        inv_level = {v: k for k, v in level.items()}
        return inv_level[max(level.get(flag, -1) for flag in flags)]

    flag_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for row in comp_diag.to_dict(orient="records"):
        comparison = str(row["comparison"])
        flag_tail = _grade(float(row["p99_over_med"]), thresholds["tail_ratio_warn"], thresholds["tail_ratio_strong"])
        flag_kurt = _grade(float(row["kurtosis"]), thresholds["kurt_warn"], thresholds["kurt_strong"])
        flag_ortho = _grade(float(row["max_|t|"]), thresholds["t_warn"], thresholds["t_strong"])
        flag_shift = _grade(
            float(row["max_shift_standardized"]),
            thresholds["max_shift_warn"],
            thresholds["max_shift_strong"],
        )

        flag_oos = "NA"
        overall_flag_comp = _worst_flag([flag_tail, flag_kurt, flag_ortho])

        flag_rows.append(
            {
                "comparison": comparison,
                "psi_tail_ratio": flag_tail,
                "psi_kurtosis": flag_kurt,
                "ortho_max_|t|": flag_ortho,
                "max_shift": flag_shift,
                "oos_moment": flag_oos,
                "overall_flag": overall_flag_comp,
            }
        )

        summary_rows.extend(
            [
                {"comparison": comparison, "metric": "se_plugin", "value": float(row["se_plugin"]), "flag": "NA"},
                {"comparison": comparison, "metric": "psi_p99_over_med", "value": float(row["p99_over_med"]), "flag": flag_tail},
                {"comparison": comparison, "metric": "psi_kurtosis", "value": float(row["kurtosis"]), "flag": flag_kurt},
                {"comparison": comparison, "metric": "max_|t|_gk", "value": float(row["max_|t|_gk"]), "flag": flag_ortho},
                {"comparison": comparison, "metric": "max_|t|_g0", "value": float(row["max_|t|_g0"]), "flag": flag_ortho},
                {"comparison": comparison, "metric": "max_|t|_mk", "value": float(row["max_|t|_mk"]), "flag": flag_ortho},
                {"comparison": comparison, "metric": "max_|t|_m0", "value": float(row["max_|t|_m0"]), "flag": flag_ortho},
                {"comparison": comparison, "metric": "max_|t|", "value": float(row["max_|t|"]), "flag": flag_ortho},
                {
                    "comparison": comparison,
                    "metric": "max_shift",
                    "value": float(row["max_shift"]),
                    "flag": flag_shift,
                },
                {"comparison": comparison, "metric": "oos_tstat_fold", "value": float(row["oos_tstat_fold"]), "flag": flag_oos},
                {"comparison": comparison, "metric": "oos_tstat_strict", "value": float(row["oos_tstat_strict"]), "flag": flag_oos},
            ]
        )

    flags_by_comp = pd.DataFrame(flag_rows)

    if flags_by_comp.empty:
        global_flags = {
            "psi_tail_ratio": "NA",
            "psi_kurtosis": "NA",
            "ortho_max_|t|_gk": "NA",
            "ortho_max_|t|_g0": "NA",
            "ortho_max_|t|_mk": "NA",
            "ortho_max_|t|_m0": "NA",
            "ortho_max_|t|": "NA",
            "max_shift": "NA",
            "oos_moment": "NA",
        }
        overall_flag = "NA"
    else:
        global_flags = {
            "psi_tail_ratio": _worst_flag(flags_by_comp["psi_tail_ratio"].tolist()),
            "psi_kurtosis": _worst_flag(flags_by_comp["psi_kurtosis"].tolist()),
            "ortho_max_|t|": _worst_flag(flags_by_comp["ortho_max_|t|"].tolist()),
            "oos_moment": _worst_flag(flags_by_comp["oos_moment"].tolist()),
            "ortho_max_|t|_gk": _grade(float(np.nanmax(comp_diag["max_|t|_gk"].to_numpy(dtype=float))), thresholds["t_warn"], thresholds["t_strong"]),
            "ortho_max_|t|_g0": _grade(float(np.nanmax(comp_diag["max_|t|_g0"].to_numpy(dtype=float))), thresholds["t_warn"], thresholds["t_strong"]),
            "ortho_max_|t|_mk": _grade(float(np.nanmax(comp_diag["max_|t|_mk"].to_numpy(dtype=float))), thresholds["t_warn"], thresholds["t_strong"]),
            "ortho_max_|t|_m0": _grade(float(np.nanmax(comp_diag["max_|t|_m0"].to_numpy(dtype=float))), thresholds["t_warn"], thresholds["t_strong"]),
        }
        overall_flag = _worst_flag(list(global_flags.values()))
        global_flags["max_shift"] = _worst_flag(flags_by_comp["max_shift"].tolist())

    report: Dict[str, Any] = {
        "params": {
            "score": score,
            "trimming_threshold": float(trimming_thr),
            "normalize_ipw": bool(normalize_ipw),
            "influence_level": "observation",
            "orthogonality_normalize_ipw": bool(normalize_ipw),
        },
        "orthogonality_derivatives": ortho_df,
        "orthogonality_max_t": ortho_max,
        "influence_diagnostics": {
            "by_comparison": infl_df,
            "top_influential": top_influential,
        },
        "fold_stability": oos,
        "oos_moment_test": {**oos, "available": False},
        "flags": global_flags,
        "flags_by_comparison": flags_by_comp,
        "thresholds": thresholds,
        "overall_flag": overall_flag,
        "meta": {
            "n": int(y.size),
            "K": int(k),
            "comparisons": comparisons,
            "used_estimator_psi": bool(used_estimator_psi),
            "orthogonality_derivatives_use_score_normalization": True,
        },
    }

    if return_summary:
        summary = pd.DataFrame(
            summary_rows,
            columns=["comparison", "metric", "value", "flag"],
        )
        report["summary"] = summary

    return report


__all__ = ["run_score_diagnostics"]
