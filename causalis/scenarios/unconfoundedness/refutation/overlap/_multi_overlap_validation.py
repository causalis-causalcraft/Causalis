"""Overlap diagnostics for multi-treatment unconfoundedness."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts import CausalData, MultiCausalData
from .._one_hot import check_external_sample, validate_one_hot_data
from ._grouped_support import SortedSupportSample, empty_problem_groups, validate_confounder_bins
from .overlap_validation import (
    _CALIBRATION_THRESHOLDS, _SUPPORT_THRESHOLDS, _CaliperSupport, _auc_from_sorted_controls,
    _calibration_report, _grade_support_rate, _ks_statistic_from_sorted, _sorted_propensity_overlap,
)

_DEFAULT_OVERLAP_THRESHOLDS: Dict[str, float] = {
    **_CALIBRATION_THRESHOLDS,
    **_SUPPORT_THRESHOLDS,
    "edge_mass_warn_001": 0.02,
    "edge_mass_strong_001": 0.05,
    "ks_warn": 0.30,
    "ks_strong": 0.40,
    "auc_warn": 0.80,
    "auc_strong": 0.90,
    "ess_ratio_warn": 0.30,
    "ess_ratio_strong": 0.15,
    "clip_share_warn": 0.02,
    "clip_share_strong": 0.05,
}


def _grade(value: float, warn: float, strong: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    v = float(value)
    if v < warn:
        return "GREEN"
    if v < strong:
        return "YELLOW"
    return "RED"


def _grade_larger_better(value: float, warn: float, strong: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    v = float(value)
    if v >= warn:
        return "GREEN"
    if v >= strong:
        return "YELLOW"
    return "RED"


def _comparison_label(baseline: str, treatment: str) -> str:
    return f"{baseline} vs {treatment}"


def _pairwise_propensity_overlap(
    p_treated: np.ndarray, p_baseline: np.ndarray, treated: np.ndarray, score: str,
) -> tuple[np.ndarray, float, float, _CaliperSupport | None, SortedSupportSample | None]:
    """Share the pair's score order between separation and caliper diagnostics."""
    clipped_treated = np.clip(p_treated, 1e-12, 1.0 - 1e-12)
    clipped_baseline = np.clip(p_baseline, 1e-12, 1.0 - 1e-12)
    pair_score = np.clip(clipped_treated / (clipped_treated + clipped_baseline), 1e-12, 1.0 - 1e-12)

    # Condition on the raw arm probabilities before clipping for the support
    # logit. Even a very small total probability can give a well-defined ratio.
    total = p_treated + p_baseline
    conditional = np.divide(p_treated, total, out=np.full_like(total, np.nan), where=total > 0)
    n_treated = np.count_nonzero(treated)
    support = sample = None
    if min(n_treated, treated.size - n_treated) >= 2 and np.isfinite(conditional).all():
        ks, auc, support, sample = _sorted_propensity_overlap(conditional, treated, score)
        if np.array_equal(conditional, pair_score):
            return pair_score, ks, auc, support, sample

    # Preserve the existing separation metrics when clipping changes the
    # pair scores or when the empirical caliper cannot be computed.
    treated_sorted = np.sort(pair_score[treated])
    baseline_sorted = np.sort(pair_score[~treated])
    ks = _ks_statistic_from_sorted(treated_sorted, baseline_sorted)
    auc = _auc_from_sorted_controls(treated_sorted, baseline_sorted)
    return pair_score, ks, auc, support, sample


def _ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    s = float(np.sum(w))
    q = float(np.sum(w ** 2))
    return float((s * s) / q) if q > 0.0 else float("nan")


def _weight_tail_stats(weights: np.ndarray) -> Dict[str, float]:
    values = np.asarray(weights, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"q99": float("nan"), "median": float("nan")}
    try:
        q99 = np.quantile(values, 0.99, method="linear")
    except TypeError:
        q99 = np.quantile(values, 0.99)
    return {"q99": float(q99), "median": float(np.median(values))}


def _build_overlap_summary_long(by_comparison: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for row in by_comparison.to_dict(orient="records"):
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "target_low_propensity_share",
                "value": float(row["target_low_propensity_share"]),
                "flag": str(row["flag_target_support"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "edge_0.01_below",
                "value": float(row["edge_0.01_below"]),
                "flag": str(row["flag_edge_001"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "edge_0.01_above",
                "value": float(row["edge_0.01_above"]),
                "flag": str(row["flag_edge_001"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "KS",
                "value": float(row["ks"]),
                "flag": str(row["flag_ks"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "AUC",
                "value": float(row["auc"]),
                "flag": str(row["flag_auc"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "support_rate",
                "value": row["support_rate"],
                "flag": row["flag_support_rate"],
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "unsupported_n",
                "value": row["unsupported_n"],
                "flag": "NA",
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "ESS_treated_ratio",
                "value": float(row["ess_ratio_treated"]),
                "flag": str(row["flag_ess_treated"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "ESS_baseline_ratio",
                "value": float(row["ess_ratio_baseline"]),
                "flag": str(row["flag_ess_baseline"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "clip_m_total",
                "value": float(row["clip_m_total"]),
                "flag": str(row["flag_clip_m"]),
            }
        )
        rows.append(
            {
                "comparison": str(row["comparison"]),
                "metric": "overlap_pass",
                "value": bool(row["pass"]),
                "flag": str(row["overall_flag"]),
            }
        )
    return pd.DataFrame(rows, columns=["comparison", "metric", "value", "flag"])


def run_overlap_diagnostics(
    data: CausalData | MultiCausalData,
    estimate: MultiCausalEstimate,
    *,
    check_confounders: bool = False,
    confounder_bins: int = 5,
    thresholds: Optional[Dict[str, float]] = None,
    n_bins: int = 10,
    use_hajek: Optional[bool] = None,
    return_summary: bool = True,
    auc_flip_margin: float = 0.05,
) -> Dict[str, Any]:
    """Run multi-treatment overlap diagnostics from data and estimate.

    Diagnostics are computed pairwise between baseline treatment 0 and each
    active treatment k using P(D=k | X, D in {0, k}) for separation.
    Within each observed pair, support_rate measures the share with an opposite-arm
    neighbour within 0.2 pooled within-arm standard deviations of the logit of
    the conditional propensity. ATE uses the smaller directional rate and ATTE
    uses the active-arm rate. The support metrics are unavailable for a pair
    with fewer than two observations in either arm or a zero total probability
    for its two arms on any observed row in the pair.

    With check_confounders=True, problem_groups shows each comparison, fitted
    confounder and observed level or interval with a positive unsupported_n.
    Matching within groups uses the caliper fitted to the entire pair.
    Confounders with more than ten values in the pair use confounder_bins
    quantile groups (default five). Pairs with unavailable support are skipped.
    For ATE, target_low_propensity_share counts rows across the full population
    where either arm has probability below 0.01. For ATTE it counts active-arm
    rows where the control probability is below 0.01. Clipping shares use the
    same target population and the configured probability floor. ATTE keeps
    pairwise separation descriptive because controls may lie outside its target.
    Weight ESS and tails use the fitted propensities after clipping. ATE
    uses inverse propensities with Hájek normalization over the full sample
    when requested. ATTE uses constant treated weights and baseline odds P(D=k|X)/P(D=0|X).
    ESS describes row-weight concentration, not variance-adjusted information.
    """

    validate_one_hot_data(data, estimate)
    if check_confounders:
        confounder_bins = validate_confounder_bins(confounder_bins)

    diag = estimate.diagnostic_data
    if diag is None:
        raise ValueError(
            "Missing estimate.diagnostic_data. "
            "Call estimate(diagnostic_data=True) first."
        )

    m_diag_raw = getattr(diag, "m_hat", None)
    if m_diag_raw is None:
        raise ValueError("estimate.diagnostic_data must include `m_hat` and `d`.")
    m_raw = getattr(diag, "m_hat_raw", None)
    if m_raw is None:
        m_raw = m_diag_raw
    d_raw = getattr(diag, "d", None)
    if d_raw is None or (check_confounders and estimate.confounders):
        check_external_sample(data, estimate)
    if d_raw is None:
        d_raw = data.df[data.treatment_names].to_numpy(dtype=np.int8, copy=False)

    m = np.asarray(m_raw, dtype=float)
    m_post = np.asarray(m_diag_raw, dtype=float)
    d = np.asarray(d_raw)
    if m.ndim != 2 or m_post.ndim != 2 or d.ndim != 2:
        raise ValueError("For multi-treatment overlap diagnostics, `m_hat` and `d` must be 2D (n, K).")
    if m.shape != d.shape or m_post.shape != d.shape:
        raise ValueError("`m_hat` and `d` must have the same shape (n, K).")

    n, k = m.shape
    if k < 2:
        raise ValueError("Need at least 2 treatment columns for overlap diagnostics.")

    score_raw = getattr(diag, "score", None) or estimate.estimand
    score = str(score_raw).upper()
    if score not in {"ATE", "ATTE"}:
        raise ValueError(
            "Multi-treatment overlap diagnostics support only ATE or ATTE. "
            f"Got score={score_raw!r}."
        )

    treatment_names = list(estimate.treatment)
    baseline_name = str(treatment_names[0])

    if use_hajek is None:
        norm = getattr(diag, "normalize_ipw", None)
        if norm is None:
            norm = estimate.model_options.get("normalize_ipw", False)
        use_hajek = bool(norm)
    if score == "ATTE":
        use_hajek = False

    threshold_values = dict(_DEFAULT_OVERLAP_THRESHOLDS)
    if isinstance(thresholds, dict):
        threshold_values.update({str(key): float(val) for key, val in thresholds.items()})

    trimming_threshold = getattr(diag, "trimming_threshold", None)
    if trimming_threshold is None:
        trimming_threshold = estimate.model_options.get("trimming_threshold", None)
    if trimming_threshold is not None and np.isfinite(float(trimming_threshold)):
        trimming_threshold = float(trimming_threshold)
    else:
        trimming_threshold = None

    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    if k != len(treatment_names):
        raise ValueError("Treatment names and diagnostic columns must have the same length.")
    calibration_by_arm = {}
    mask_baseline = d[:, 0] > 0.5
    fitted_baseline = m_post[mask_baseline, 0]
    calibration_by_arm[baseline_name] = _calibration_report(
        m[:, 0], mask_baseline, n_bins=n_bins, thresholds=threshold_values,
    )

    comparison_rows: List[Dict[str, Any]] = []
    problem_tables: list[pd.DataFrame] = []

    for tr_idx in range(1, k):
        tr_name = str(treatment_names[tr_idx])
        comparison = _comparison_label(baseline_name, tr_name)

        mask_treated = d[:, tr_idx] > 0.5
        mask_pair = mask_baseline | mask_treated

        if not np.any(mask_baseline) or not np.any(mask_treated):
            raise ValueError(
                f"Both groups must have at least one observation for comparison {comparison}."
            )

        calibration_by_arm[tr_name] = _calibration_report(
            m[:, tr_idx], mask_treated, n_bins=n_bins, thresholds=threshold_values,
        )
        pair_score, ks, auc, support, sample = _pairwise_propensity_overlap(
            m[mask_pair, tr_idx], m[mask_pair, 0], mask_treated[mask_pair], score,
        )
        edge_low = float(np.mean(pair_score < 0.01))
        edge_high = float(np.mean(pair_score > 0.99))
        support_rate = support.rate if support is not None else np.nan
        flag_support_rate = "NA"
        if support is not None:
            flag_support_rate = _grade_support_rate(
                support_rate, warn_threshold=threshold_values["support_rate_warn"],
                strong_threshold=threshold_values["support_rate_strong"],
            )
        if check_confounders and sample is not None and estimate.confounders:
            positions = np.flatnonzero(mask_pair)
            confounders = (data.df[name].iloc[positions] for name in estimate.confounders)
            problems = sample.problem_groups(confounders, confounder_bins)
            if not problems.empty:
                problems.insert(0, "comparison", comparison)
                problem_tables.append(problems)
        del sample

        target = mask_treated if score == "ATTE" else slice(None)
        target_baseline = m[target, 0]
        target_treated = m[target, tr_idx]
        low_support = target_baseline < 0.01
        if score == "ATE":
            low_support |= target_treated < 0.01
        target_low_share = float(np.mean(low_support))
        flag_target_support = _grade(
            target_low_share, threshold_values["edge_mass_warn_001"], threshold_values["edge_mass_strong_001"]
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            if score == "ATTE":
                treated_nonzero = np.ones(np.count_nonzero(mask_treated))
                baseline_nonzero = m_post[mask_baseline, tr_idx] / fitted_baseline
            else:
                treated_nonzero = 1.0 / m_post[mask_treated, tr_idx]
                baseline_nonzero = 1.0 / fitted_baseline
                if use_hajek:
                    # The other treatment arms contribute zero to each sum
                    # and count toward the fitted ATE population of size n.
                    treated_nonzero /= treated_nonzero.sum() / n
                    baseline_nonzero /= baseline_nonzero.sum() / n

        n_treated_pair = int(treated_nonzero.size)
        n_baseline_pair = int(baseline_nonzero.size)

        ess_treated = _ess(treated_nonzero)
        ess_baseline = _ess(baseline_nonzero)
        ess_ratio_treated = (
            float(ess_treated / max(n_treated_pair, 1))
            if np.isfinite(ess_treated)
            else float("nan")
        )
        ess_ratio_baseline = (
            float(ess_baseline / max(n_baseline_pair, 1))
            if np.isfinite(ess_baseline)
            else float("nan")
        )

        tails_treated = _weight_tail_stats(treated_nonzero)
        tails_baseline = _weight_tail_stats(baseline_nonzero)

        if trimming_threshold is not None and 0.0 < trimming_threshold < 0.5:
            clip_t_mask = target_treated <= trimming_threshold
            clip_b_mask = target_baseline <= trimming_threshold
            clip_t = float(np.mean(clip_t_mask))
            clip_b = float(np.mean(clip_b_mask))
            clip_total = clip_b if score == "ATTE" else float(np.mean(clip_t_mask | clip_b_mask))
        else:
            clip_t = float("nan")
            clip_b = float("nan")
            clip_total = float("nan")

        if edge_low > threshold_values["edge_mass_strong_001"] or edge_high > threshold_values["edge_mass_strong_001"]:
            flag_edge_001 = "RED"
        elif edge_low > threshold_values["edge_mass_warn_001"] or edge_high > threshold_values["edge_mass_warn_001"]:
            flag_edge_001 = "YELLOW"
        else:
            flag_edge_001 = "GREEN"

        flag_ks = _grade(float(ks), threshold_values["ks_warn"], threshold_values["ks_strong"])

        if np.isfinite(auc):
            separation = max(float(auc), float(1.0 - auc))
            flag_auc = _grade(separation, threshold_values["auc_warn"], threshold_values["auc_strong"])
            if auc < (0.5 - float(auc_flip_margin)) and flag_auc == "GREEN":
                flag_auc = "YELLOW"
        else:
            flag_auc = "NA"

        flag_ess_treated = _grade_larger_better(
            ess_ratio_treated,
            threshold_values["ess_ratio_warn"],
            threshold_values["ess_ratio_strong"],
        )
        flag_ess_baseline = _grade_larger_better(
            ess_ratio_baseline,
            threshold_values["ess_ratio_warn"],
            threshold_values["ess_ratio_strong"],
        )

        if np.isfinite(clip_total):
            flag_clip_m = _grade(
                clip_total,
                threshold_values["clip_share_warn"],
                threshold_values["clip_share_strong"],
            )
        else:
            flag_clip_m = "NA"

        level = {"NA": -1, "GREEN": 0, "YELLOW": 1, "RED": 2}
        inv_level = {value: key for key, value in level.items()}
        flags = [flag_target_support, flag_support_rate, flag_ess_treated, flag_ess_baseline, flag_clip_m]
        if score == "ATE":
            flags.extend([flag_edge_001, flag_ks, flag_auc])
        overall_flag = inv_level[max(level[flag] for flag in flags)]

        comparison_rows.append(
            {
                "comparison": comparison,
                "n_pair": int(np.sum(mask_pair)),
                "n_target": int(target_baseline.size),
                "target_low_propensity_share": target_low_share,
                "n_treated": n_treated_pair,
                "n_baseline": n_baseline_pair,
                "edge_0.01_below": edge_low,
                "edge_0.01_above": edge_high,
                "ks": float(ks),
                "auc": float(auc),
                "support_rate_treated": support.treated_rate if support is not None else np.nan,
                "support_rate_baseline": support.control_rate if support is not None else np.nan,
                "support_rate": support_rate,
                "support_caliper": support.caliper if support is not None else np.nan,
                "unsupported_n": support.unsupported_n if support is not None else np.nan,
                "ess_ratio_treated": ess_ratio_treated,
                "ess_ratio_baseline": ess_ratio_baseline,
                "tails_treated_q99": float(tails_treated["q99"]),
                "tails_treated_median": float(tails_treated["median"]),
                "tails_baseline_q99": float(tails_baseline["q99"]),
                "tails_baseline_median": float(tails_baseline["median"]),
                "clip_m_treated": clip_t,
                "clip_m_baseline": clip_b,
                "clip_m_total": clip_total,
                "flag_edge_001": flag_edge_001,
                "flag_target_support": flag_target_support,
                "flag_support_rate": flag_support_rate,
                "flag_ks": flag_ks,
                "flag_auc": flag_auc,
                "flag_ess_treated": flag_ess_treated,
                "flag_ess_baseline": flag_ess_baseline,
                "flag_clip_m": flag_clip_m,
                "overall_flag": overall_flag,
                "pass": overall_flag in {"GREEN", "NA"},
            }
        )

    by_comparison = pd.DataFrame(comparison_rows)
    level = {"NA": -1, "GREEN": 0, "YELLOW": 1, "RED": 2}
    inv_level = {value: key for key, value in level.items()}
    overall_flag = inv_level[
        max(level.get(flag, -1) for flag in by_comparison["overall_flag"].tolist())
    ]

    report: Dict[str, Any] = {
        "params": {
            "score": score,
            "n_bins": n_bins,
            "use_hajek": bool(use_hajek),
            "thresholds": threshold_values,
            "auc_flip_margin": float(auc_flip_margin),
        },
        "calibration": {"by_arm": calibration_by_arm},
        "overlap": {
            "by_comparison": by_comparison,
            "comparisons": by_comparison["comparison"].tolist(),
            "pass": bool(np.all(by_comparison["pass"].to_numpy(dtype=bool))),
        },
        "overall_flag": overall_flag,
        "meta": {
            "n": int(n),
            "K": int(k),
            "treatment_names": list(treatment_names),
            "baseline_treatment": baseline_name,
            "trimming_threshold": trimming_threshold,
            "propensity_source": "m_hat_raw" if getattr(diag, "m_hat_raw", None) is not None else "m_hat",
            "weight_propensity_source": "m_hat",
        },
    }

    if return_summary:
        report["summary"] = _build_overlap_summary_long(by_comparison=by_comparison)

    if check_confounders:
        if problem_tables:
            report["problem_groups"] = pd.concat(problem_tables, ignore_index=True)
        else:
            empty = empty_problem_groups()
            empty.insert(0, "comparison", pd.Series(dtype=object))
            report["problem_groups"] = empty

    return report


__all__ = ["run_overlap_diagnostics"]
