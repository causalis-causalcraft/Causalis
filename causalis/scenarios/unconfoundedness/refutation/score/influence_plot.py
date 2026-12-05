"""Lightweight plots for the most influential score contributions."""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from causalis.data_contracts.causal_estimate import CausalEstimate
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts import MultiCausalData
from causalis.dgp.causaldata import CausalData
from ..._multi_utils import _trim_multiclass_propensity
from ._multi_score_validation import _score_signals
from .._arm_plots import selected_arms, finish_figure
from .._one_hot import check_external_sample, fitted_arm_names
from causalis.scenarios.unconfoundedness.refutation._shared import (
    _aligned_data_array,
    _resolve_cluster_context,
)

from .score_validation import (
    _aipw_score_ate,
    _aipw_score_atte,
    _aggregate_cluster_influence,
    _normalize_score,
    _resolve_normalize_ipw,
    _score_propensities,
    _updated_binary_scores,
    _resolve_influence_level,
    _resolve_saved_ate_weights,
    _uses_legacy_ate_variance,
)


def _resolve_data_for_labels(
    data: Optional[CausalData],
    estimate: CausalEstimate,
) -> Optional[CausalData]:
    """Resolve a CausalData source for labeling plotted observations."""
    if data is not None:
        return data

    # A live model can have been refitted or its data mutated since this
    # estimate was saved. Only explicit, verified data supplies display labels.
    return None


def _labels_from_user_id(
    label_data: Optional[CausalData],
    row_index: np.ndarray,
) -> np.ndarray:
    """Prefer user_id labels when available; otherwise fall back to row indices."""
    idx = np.asarray(row_index, dtype=int).ravel()
    if label_data is not None and getattr(label_data, "user_id_name", None):
        user_ids = label_data.user_id
        if len(user_ids) > 0 and idx.size > 0 and int(np.max(idx)) < len(user_ids):
            return user_ids.iloc[idx].astype(str).to_numpy(dtype=object)
    return idx.astype(str)


def _top_k_indices(abs_psi: np.ndarray, top_k: int) -> np.ndarray:
    """Return indices of the largest ``top_k`` absolute influences in descending order."""
    values = np.asarray(abs_psi, dtype=float).ravel()
    n = int(values.size)
    if n == 0:
        return np.zeros(0, dtype=int)

    k = min(max(int(top_k), 1), n)
    if k == n:
        return np.argsort(-values)

    idx = np.argpartition(-values, k - 1)[:k]
    return idx[np.argsort(-values[idx])]


def _resolve_inputs(
    estimate: CausalEstimate,
    data: Optional[CausalData],
    overlap_threshold: Optional[float],
    use_estimator_psi: bool,
) -> dict[str, object]:
    """Resolve arrays needed for lightweight top-influence plotting."""
    diagnostic_data = estimate.diagnostic_data
    if diagnostic_data is None:
        raise ValueError(
            "Missing estimate.diagnostic_data. "
            "Fit IRM with store_diagnostics=True and call estimate() first."
        )

    cache = getattr(diagnostic_data, "score_plot_cache", None)
    if isinstance(cache, dict) and use_estimator_psi and overlap_threshold is None:
        required = {"score", "overlap_threshold", "d", "m_clipped", "psi"}
        if required.issubset(set(cache.keys())):
            d_cached = np.asarray(cache.get("d"), dtype=float).ravel()
            m_cached = np.asarray(cache.get("m_clipped"), dtype=float).ravel()
            psi_cached = np.asarray(cache.get("psi"), dtype=float).ravel()
            row_index_cached = np.asarray(
                cache.get("row_index", np.arange(d_cached.size, dtype=int)),
                dtype=int,
            ).ravel()
            n_cached = d_cached.size
            if (
                n_cached > 0
                and m_cached.size == n_cached
                and psi_cached.size == n_cached
                and row_index_cached.size == n_cached
                and np.all(np.isfinite(d_cached))
                and np.all(np.isfinite(m_cached))
                and np.all(np.isfinite(psi_cached))
            ):
                context = _resolve_cluster_context(data, estimate, n_cached)
                if not np.array_equal(row_index_cached, context.row_positions):
                    raise ValueError("Cached influence row positions do not match the estimation sample.")
                return {
                    "score": str(cache.get("score", "ATE")),
                    "overlap_threshold": float(cache.get("overlap_threshold", 0.0)),
                    "d": d_cached,
                    "m_clipped": m_cached,
                    "psi": psi_cached,
                    "row_index": row_index_cached,
                    "context": context,
                }

    m_raw = getattr(diagnostic_data, "m_hat", None)
    g0_raw = getattr(diagnostic_data, "g0_hat", None)
    if m_raw is None or g0_raw is None:
        raise ValueError("estimate.diagnostic_data must include `m_hat` and `g0_hat`.")

    score = _normalize_score(getattr(diagnostic_data, "score", estimate.estimand))
    overlap_thr, m, retained_rows = _score_propensities(estimate, overlap_threshold)
    normalize_ipw = _resolve_normalize_ipw(score, diagnostic_data, estimate)

    y_raw = getattr(diagnostic_data, "y", None)
    if y_raw is None:
        if data is None:
            raise ValueError("diagnostic_data must include `y`, or pass `data` for fallback.")
        y_raw = _aligned_data_array(data, diagnostic_data, str(estimate.outcome))

    d_raw = getattr(diagnostic_data, "d", None)
    if d_raw is None:
        if data is None:
            raise ValueError("diagnostic_data must include `d`, or pass `data` for fallback.")
        d_raw = _aligned_data_array(data, diagnostic_data, str(estimate.treatment))

    g1_raw = getattr(diagnostic_data, "g1_hat", None)
    if g1_raw is None:
        g1_raw = np.asarray(g0_raw, dtype=float)

    psi_raw = getattr(diagnostic_data, "psi", None) if use_estimator_psi and overlap_threshold is None else None

    y = np.asarray(y_raw, dtype=float).ravel()
    d = np.asarray(d_raw, dtype=float).ravel()
    g0 = np.asarray(g0_raw, dtype=float).ravel()
    g1 = np.asarray(g1_raw, dtype=float).ravel()

    n = int(y.size)
    if any(arr.size != n for arr in (d, g0, g1, m)):
        raise ValueError("All diagnostic arrays must have matching sample size n.")
    context = _resolve_cluster_context(data, estimate, n)

    psi = None
    if psi_raw is not None:
        psi_tmp = np.asarray(psi_raw, dtype=float).ravel()
        if psi_tmp.size == n:
            psi = psi_tmp
    if score == "ATE" and psi is None:
        w, w_bar = _resolve_saved_ate_weights(estimate, n)
    else:
        w = np.ones(n, dtype=float)
        w_bar = np.ones(n, dtype=float)

    finite_rows = (
        retained_rows & np.isfinite(y)
        & np.isfinite(d)
        & np.isfinite(g0)
        & np.isfinite(g1)
        & np.isfinite(m)
        & np.isfinite(w)
        & np.isfinite(w_bar)
    )
    if psi is not None:
        finite_rows = finite_rows & np.isfinite(psi)

    if not np.all(finite_rows):
        y, d, g0, g1, m = (arr[finite_rows] for arr in (y, d, g0, g1, m))
        w, w_bar = w[finite_rows], w_bar[finite_rows]
        psi = psi[finite_rows] if psi is not None else None
        context = context.subset(finite_rows)
    row_index = context.row_positions
    d = (d > 0.5).astype(float)

    if y.size == 0:
        raise ValueError("No finite observations available for influence plotting.")

    theta = float(estimate.value)
    if overlap_threshold is not None:
        _, psi, _, _ = _updated_binary_scores(
            y, d, g0, g1, m, w, w_bar, score, overlap_thr, normalize_ipw,
        )
    elif psi is None:
        if score == "ATE":
            psi = _aipw_score_ate(
                y=y,
                d=d,
                g0=g0,
                g1=g1,
                m=m,
                theta=theta,
                overlap_threshold=overlap_thr,
                normalize_ipw=normalize_ipw,
                w=w,
                w_bar=w_bar,
                legacy_fixed_normalizers=_uses_legacy_ate_variance(estimate),
            )
        else:
            psi = _aipw_score_atte(
                y=y,
                d=d,
                g0=g0,
                m=m,
                theta=theta,
                overlap_threshold=overlap_thr,
            )

    resolved = {
        "score": score,
        "overlap_threshold": float(overlap_thr),
        "d": d,
        "m_clipped": np.clip(m, overlap_thr, 1.0 - overlap_thr),
        "psi": np.asarray(psi, dtype=float).ravel(),
        "row_index": row_index,
        "context": context,
    }
    try:
        # Finite filtering changes the cached sample; keep the original cache
        # contract so a second call cannot lose the overlap/cluster row map.
        if np.all(finite_rows) and use_estimator_psi and overlap_threshold is None:
            diagnostic_data.score_plot_cache = {key: value for key, value in resolved.items() if key != "context"}
    except Exception:
        pass
    return resolved


def _one_hot_influence(estimate, data, *, overlap_threshold, use_estimator_psi, top_k,
                       influence_level, annotate, treatment_idx, figsize, dpi, font_scale,
                       save, save_dpi, transparent):
    """Rank the full-sample influence function separately for each active contrast."""
    diag = estimate.diagnostic_data
    if diag is None:
        raise ValueError("Missing estimate.diagnostic_data. Fit IRM with store_diagnostics=True.")
    if influence_level not in {"auto", "row"}:
        raise ValueError("One-hot influence_level must be 'auto' or 'row'; cluster inference is unavailable.")
    if int(top_k) <= 0:
        raise ValueError("top_k must be a positive integer.")
    if data is not None:
        check_external_sample(data, estimate)
    names = fitted_arm_names(estimate)
    indices = selected_arms(treatment_idx, len(names), include_control=False)
    if np.shape(estimate.value) != (len(names) - 1,):
        raise ValueError("Estimate must contain one value per active contrast.")
    m = np.asarray(diag.m_hat)
    if m.ndim != 2 or m.shape[1] != len(names):
        raise ValueError("Propensities must have shape (n, K) matching the treatment arms.")
    if overlap_threshold is not None:
        raw = diag.m_hat_raw
        if raw is None and overlap_threshold != diag.trimming_threshold:
            raise ValueError("An alternate overlap_threshold requires saved raw propensities.")
        if raw is not None:
            m = _trim_multiclass_propensity(raw, overlap_threshold)
    if diag.d is None and data is None:
        raise ValueError("Diagnostics must include d, or pass matching data.")
    d = (data.df[names].to_numpy(dtype=np.int8) if diag.d is None else np.asarray(diag.d))
    if d.shape != m.shape or not len(d):
        raise ValueError("Treatment assignments and propensities must have matching, nonempty shapes.")
    counts = np.zeros(len(d), dtype=np.intp)
    for j in range(len(names)):
        if not np.all((d[:, j] == 0) | (d[:, j] == 1)):
            raise ValueError("Treatment assignments must be one-hot binary indicators.")
        if not np.all((m[:, j] >= 0) & (m[:, j] <= 1)):
            raise ValueError("Propensities must be finite probabilities in [0,1].")
        counts += d[:, j].astype(bool, copy=False)
    if not (counts == 1).all():
        raise ValueError("Expected one-hot assignments with exactly one observed arm per row.")
    n = len(d)
    score = str(estimate.estimand).upper()
    if score not in {"ATE", "ATTE"}:
        raise ValueError("One-hot influence plots require ATE or ATTE.")
    normalize = _resolve_normalize_ipw(score, diag, estimate)
    legacy_hajek = normalize and estimate.model_options.get("se_approx_hajek", True)
    saved = diag.psi if use_estimator_psi and overlap_threshold is None and not legacy_hajek else None
    if saved is not None and np.shape(saved) != (n, len(names) - 1):
        raise ValueError("Saved influence must contain one column per active contrast.")
    if saved is None:
        y = diag.y
        if y is None and data is not None:
            y = data.df[estimate.outcome].to_numpy(copy=False)
        if y is None or diag.g_hat is None or np.size(y) != n or np.shape(diag.g_hat) != m.shape:
            raise ValueError("Recomputing influence requires aligned outcomes and arm-specific g_hat.")
        y = np.asarray(y).reshape(-1)
        g = np.asarray(diag.g_hat)
    top_n = min(n, int(top_k))
    size = figsize or (10.5, len(indices) * max(3.6, 1.5 + 0.23 * top_n))
    with mpl.rc_context({"font.size": 9 * font_scale}):
        fig, axes = plt.subplots(len(indices), 2, squeeze=False, figsize=size, dpi=dpi)
        for (rank_ax, prop_ax), k in zip(axes, indices):
            theta = estimate.value[k - 1]
            if saved is not None:
                psi = np.asarray(saved)[:, k - 1]
            else:
                arms = [0, k]
                if not d[:, k].any() or np.any(m[:, 0] <= 0) or (score == "ATE" and np.any(m[:, k] <= 0)):
                    raise ValueError("Recomputing influence requires support in the active and control arms.")
                target = None if overlap_threshold is not None else [theta]
                columns, _ = _score_signals(y, d[:, arms], g[:, arms], m[:, arms], target, score, normalize)
                psi = columns[:, 0]
            if not np.isfinite(psi).all():
                raise ValueError("Influence contains non-finite contributions.")
            positions = _top_k_indices(np.abs(psi), top_n)
            magnitude = np.abs(psi[positions])
            labels = positions if data is None or not data.user_id_name else data.df[data.user_id_name].iloc[positions]
            actual_arms = d[positions].argmax(axis=1)
            colors = plt.get_cmap("tab20")(actual_arms % 20)
            rank_ax.barh(np.arange(top_n), magnitude, color=colors)
            rank_ax.set_yticks(np.arange(top_n), [str(label) for label in labels])
            rank_ax.invert_yaxis()
            rank_ax.set_xlabel("Absolute influence")
            rank_ax.set_ylabel("User ID" if data is not None and data.user_id_name else "Row position")
            rank_ax.set_title(f"{names[k]} vs {names[0]} · {score}")
            for arm in np.unique(actual_arms):
                mask = actual_arms == arm
                prop_ax.scatter(m[positions[mask], k], magnitude[mask], color=colors[mask], label=names[arm])
            if annotate:
                for rank, row in enumerate(positions):
                    height = magnitude[rank]
                    rank_ax.annotate("+" if psi[row] >= 0 else "−", (height, rank), xytext=(2, 0),
                                     textcoords="offset points", va="center")
                    prop_ax.annotate(str(rank + 1), (m[row, k], height), xytext=(3, 3), textcoords="offset points")
            prop_ax.set_xlim(0, 1)
            prop_ax.set_xlabel(f"Propensity for {names[k]}")
            prop_ax.set_ylabel("Absolute influence")
            prop_ax.legend(frameon=False, title="Observed arm")
        return finish_figure(fig, save, save_dpi, dpi, transparent)


def plot_influence_instability(
    estimate: CausalEstimate | MultiCausalEstimate,
    data: CausalData | MultiCausalData | None = None,
    *,
    overlap_threshold: Optional[float] = None,
    use_estimator_psi: bool = True,
    top_k: int = 20,
    influence_level: str = "auto",
    treatment_idx: int | list[int] | None = None,
    annotate: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 220,
    font_scale: float = 1.10,
    save: Optional[str] = None,
    save_dpi: Optional[int] = None,
    transparent: bool = False,
) -> plt.Figure:
    r"""
    Plot only the most influential score contributions.

    Panels
    ------
    1. Ranked bars of the top ``k`` absolute influence contributions.
    2. Cluster influence versus cluster size, colored by treated share. Row
       mode instead plots influence versus clipped propensity by treatment arm.

    ``influence_level="auto"`` ranks cluster sums for clustered estimates and
    observations otherwise. ``"row"`` explicitly selects observation rankings;
    ``"cluster"`` requires saved or verified cluster membership. Cluster sums
    are contributions to the row-weighted estimate, not exact deletion effects.

    This replacement intentionally avoids plotting every observation. Use
    ``run_score_diagnostics(... )["summary"]`` for global tail metrics and this
    plot for a lightweight drill-down into the largest contributors.

    With one-hot treatments, each active arm has its own pair of panels.
    Pass `treatment_idx` to select one or several active arm indices (control
    has index zero). The horizontal coordinate is the active arm's generalized
    propensity. All fitted observations enter the contrast's influence function.

    Notes
    -----
    The figure ranks observations by :math:`|\hat\psi_i|`, where
    :math:`\hat\psi_i` is the fitted score contribution. Large values indicate
    observations with unusually strong leverage on the final estimate. If many
    top points sit near propensity clipping boundaries, that is usually a sign
    to inspect overlap and nuisance fit quality together.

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
    >>> fig = plot_influence_instability(estimate, data=data, top_k=15)  # doctest: +SKIP
    """

    if isinstance(estimate, MultiCausalEstimate):
        return _one_hot_influence(estimate, data, overlap_threshold=overlap_threshold,
                                  use_estimator_psi=use_estimator_psi, top_k=top_k, influence_level=influence_level,
                                  annotate=annotate, treatment_idx=treatment_idx, figsize=figsize, dpi=dpi,
                                  font_scale=font_scale, save=save, save_dpi=save_dpi, transparent=transparent)
    if treatment_idx is not None:
        raise ValueError("treatment_idx requires one-hot treatment.")
    resolved = _resolve_inputs(
        estimate=estimate,
        data=data,
        overlap_threshold=overlap_threshold,
        use_estimator_psi=use_estimator_psi,
    )
    score = str(resolved["score"])
    overlap = float(resolved["overlap_threshold"])
    d = np.asarray(resolved["d"], dtype=float)
    m_clipped = np.asarray(resolved["m_clipped"], dtype=float)
    psi = np.asarray(resolved["psi"], dtype=float)
    row_index = np.asarray(resolved["row_index"], dtype=int)
    context = resolved["context"]
    level = _resolve_influence_level(influence_level, context.codes)
    clustered = level == "cluster"
    if clustered:
        units = _aggregate_cluster_influence(psi, d, m_clipped, context.codes)
        psi, m_clipped, d = units["psi"], units["m"], units["treated_share"]

    abs_psi = np.abs(psi)
    top_idx = _top_k_indices(abs_psi, top_k=top_k)
    top_n = int(top_idx.size)
    if top_n == 0:
        raise ValueError("No observations available for top-influence plotting.")

    top_abs = np.clip(abs_psi[top_idx], 1e-12, None)
    top_signed = psi[top_idx]
    top_m = m_clipped[top_idx]
    top_x = units["n"][top_idx] if clustered else top_m
    top_d = d[top_idx]
    if clustered:
        top_labels = [context.labels[i] for i in top_idx]
    else:
        # Convert only the displayed identifiers to strings. A million-row
        # plot must not allocate a million Python string labels for top_k bars.
        top_labels = _labels_from_user_id(
            _resolve_data_for_labels(data=data, estimate=estimate), row_index[top_idx],
        )
    ranks = np.arange(1, top_n + 1)
    point_colors = plt.get_cmap("viridis")(top_d) if clustered else np.where(top_d > 0.5, "C0", "C1")
    label_key = "cluster" if clustered else "user_id"
    label_rows = [f"#{rank} {label_key}={label}" for rank, label in zip(ranks, top_labels)]
    influence_axis = r"$|\sum_{i\in g}\psi_i|$" if clustered else r"$|\psi_i|$"

    fig_size = figsize or (12.0, max(4.8, 2.4 + 0.32 * top_n))
    rc = {
        "font.size": 11 * font_scale,
        "axes.titlesize": 13 * font_scale,
        "axes.labelsize": 11 * font_scale,
        "legend.fontsize": 10 * font_scale,
        "xtick.labelsize": 10 * font_scale,
        "ytick.labelsize": 10 * font_scale,
    }

    with mpl.rc_context(rc):
        fig, (ax_rank, ax_scatter) = plt.subplots(
            1,
            2,
            figsize=fig_size,
            dpi=dpi,
            gridspec_kw={"width_ratios": [1.25, 1.0]},
        )

        y_pos = np.arange(top_n)
        ax_rank.barh(y_pos, top_abs, color=point_colors, alpha=0.88)
        ax_rank.set_yticks(y_pos, label_rows)
        ax_rank.invert_yaxis()
        ax_rank.set_xscale("log")
        ax_rank.set_xlabel(influence_axis)
        ax_rank.set_ylabel("Ranked clusters" if clustered else "Ranked observations")
        ax_rank.set_title(f"Top-{top_n} Cluster |sum psi| Contributions" if clustered else f"Top-{top_n} |psi| Contributions")
        ax_rank.grid(True, axis="x", linewidth=0.5, alpha=0.45)

        for y_tick, signed_val, abs_val in zip(y_pos, top_signed, top_abs):
            sign = "+" if signed_val >= 0.0 else "-"
            ax_rank.text(
                abs_val * 1.04,
                y_tick,
                sign,
                va="center",
                ha="left",
            )

        treated_mask = top_d > 0.5
        control_mask = ~treated_mask
        if clustered:
            ax_scatter.scatter(top_x, top_abs, s=58, c=point_colors, alpha=0.85)
            # A text key keeps the two-panel contract and avoids treating a
            # mixed-treatment cluster as a binary-treated observation.
            ax_scatter.text(0.98, 0.02, "Color: treated share (purple 0, yellow 1)",
                            transform=ax_scatter.transAxes, ha="right", va="bottom", fontsize=8 * font_scale)
        elif np.any(treated_mask):
            ax_scatter.scatter(
                top_m[treated_mask],
                top_abs[treated_mask],
                s=58,
                color="C0",
                alpha=0.85,
                label="Treated",
            )
        if not clustered and np.any(control_mask):
            ax_scatter.scatter(
                top_m[control_mask],
                top_abs[control_mask],
                s=58,
                color="C1",
                alpha=0.85,
                label="Control",
            )

        if annotate:
            for rank, x_val, y_val in zip(ranks, top_x, top_abs):
                ax_scatter.annotate(
                    f"#{rank}",
                    xy=(float(x_val), float(y_val)),
                    xytext=(5, 4),
                    textcoords="offset points",
                )

        if not clustered:
            ax_scatter.axvline(overlap, color="0.35", linestyle=":", linewidth=1.1)
            ax_scatter.axvline(1.0 - overlap, color="0.35", linestyle=":", linewidth=1.1)
            ax_scatter.set_xlim(0.0, 1.0)
        ax_scatter.set_yscale("log")
        ax_scatter.set_xlabel("Cluster size (observations)" if clustered else r"Clipped propensity $m_i$")
        ax_scatter.set_ylabel(influence_axis)
        ax_scatter.set_title("Top Influential Clusters by Size" if clustered else "Top Influential Points by Propensity")
        ax_scatter.grid(True, linewidth=0.5, alpha=0.45)
        if not clustered:
            ax_scatter.legend(frameon=False)
        ax_scatter.text(
            0.02,
            0.98,
            f"score={score}\noverlap={overlap:.4f}\ntop_k={top_n}\nlevel={level}",
            transform=ax_scatter.transAxes,
            ha="left",
            va="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "0.80",
                "alpha": 0.90,
                "boxstyle": "round,pad=0.35",
            },
        )

        for axis in fig.axes:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

        fig.tight_layout()

        if save is not None:
            ext = str(save).lower().split(".")[-1]
            _dpi = save_dpi or (300 if ext in {"png", "jpg", "jpeg", "tif", "tiff"} else dpi)
            fig.savefig(
                save,
                dpi=_dpi,
                bbox_inches="tight",
                pad_inches=0.1,
                transparent=transparent,
                facecolor="none" if transparent else "white",
            )

    plt.close(fig)
    return fig


__all__ = ["plot_influence_instability"]
