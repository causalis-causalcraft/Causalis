r"""Plotting helpers for overlap diagnostics and propensity score geometry."""

from typing import Tuple, Optional, Any, Union
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from causalis.data_contracts import CausalData, CausalEstimate, MultiCausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from .._one_hot import is_one_hot
from causalis.data_contracts.causal_diagnostic_data import UnconfoundednessDiagnosticData, MultiUnconfoundednessDiagnosticData
from causalis.scenarios.unconfoundedness._cluster_utils import compact_cluster_codes


def _resolve_overlap_diag(
    diag: Union[UnconfoundednessDiagnosticData, CausalEstimate, dict]
) -> UnconfoundednessDiagnosticData:
    """Resolve diagnostic payloads accepted by overlap plotting helpers."""
    if isinstance(diag, UnconfoundednessDiagnosticData):
        resolved = diag
    elif isinstance(diag, CausalEstimate):
        resolved = diag.diagnostic_data
    elif isinstance(diag, dict):
        resolved = diag.get("diagnostic_data", None)
    else:
        resolved = getattr(diag, "diagnostic_data", None)

    if resolved is None:
        raise ValueError(
            "plot_m_overlap expects UnconfoundednessDiagnosticData or CausalEstimate "
            "with diagnostic data. Fit IRM with store_diagnostics=True and call estimate()."
        )

    if not hasattr(resolved, "m_hat") or not hasattr(resolved, "d"):
        raise ValueError("diagnostic_data must include both `m_hat` and `d`.")

    return resolved


def plot_m_overlap(
    diag: Union[UnconfoundednessDiagnosticData, MultiUnconfoundednessDiagnosticData, CausalEstimate, MultiCausalEstimate, dict],
    clip: Tuple[float, float] = (0.01, 0.99),
    bins: Any = "fd",
    kde: bool = True,
    shade_overlap: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (9, 5.5),
    dpi: int = 220,
    font_scale: float = 1.15,
    save: Optional[str] = None,
    save_dpi: Optional[int] = None,
    transparent: bool = False,
    color_t: Optional[Any] = None,
    color_c: Optional[Any] = None,
    *,
    treatment_idx: int | list[int] | None = None,
    baseline_idx: int = 0,
    treatment_names: list[str] | None = None,
) -> plt.Figure:
    r"""
    Plot propensity distributions for scalar binary or one-hot treatment.

    For one-hot estimates, each panel displays the conditional propensity
    ``m_k / (m_baseline + m_k)`` for an arm against the selected baseline.
    It uses rows assigned to either arm in that comparison.

    Densities weight observations, including for unequal-size clusters.
    KDE overlays are descriptive smooths with boundary reflection.

    Parameters
    ----------
    diag : UnconfoundednessDiagnosticData, MultiUnconfoundednessDiagnosticData, CausalEstimate, MultiCausalEstimate or dict
        Diagnostics supplied directly or in an estimate or dictionary under
        ``diagnostic_data``. A one-hot diagnostic dictionary can also be passed
        directly. Supply one value per row in ``m_hat`` and ``d`` for scalar
        binary treatment or matching ``(n, K)`` arrays in fitted arm order
        for one-hot treatment. One-hot plots prefer ``m_hat_raw`` when it
        has the same shape as ``m_hat``.
    clip : tuple, default (0.01, 0.99)
        Quantiles to clip for KDE range.
    bins : str or int, default "fd"
        Histogram bins.
    kde : bool, default True
        Whether to show KDE.
    shade_overlap : bool, default True
        Whether to shade the overlap area.
    ax : matplotlib.axes.Axes, optional
        Existing axes for a single treatment comparison.
    figsize : tuple, default (9, 5.5)
        Figure size for a single comparison. A multi-panel figure scales
        with the layout.
    dpi : int, default 220
        Dots per inch.
    font_scale : float, default 1.15
        Font scaling factor.
    save : str, optional
        Path to save the figure.
    save_dpi : int, optional
        DPI for saving.
    transparent : bool, default False
        Whether to save with transparency.
    color_t : color, optional
        Color for treated group.
    color_c : color, optional
        Color for control group.
    treatment_idx : int or list of int, optional
        One-hot arm indices to compare with the baseline. Defaults to all
        indices other than ``baseline_idx``.
    baseline_idx : int, default 0
        One-hot arm index used as the reference. Index zero is the fitted
        control.
    treatment_names : list of str, optional
        Display labels in one-hot column order, including the baseline.
        Defaults to saved arm names when available or to column indices.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.

    Notes
    -----
    With scalar binary treatment the plot compares treated and control
    distributions of :math:`m(X) = \mathbb{P}(D=1 \mid X)`. Good overlap
    means both groups place noticeable mass in the same regions of the
    unit interval. Clear separation or strong piling-up near `0` and `1`
    is a warning sign for unstable weighting.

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
    >>> fig = plot_m_overlap(estimate)
    """

    if is_one_hot(diag):
        from ._multi_overlap_plot import plot_m_overlap as plot_multi_overlap
        return plot_multi_overlap(
            diag, clip, bins, kde, shade_overlap, ax, figsize, dpi, font_scale, save,
            save_dpi, transparent, color_t, color_c, treatment_idx=treatment_idx,
            baseline_idx=baseline_idx, treatment_names=treatment_names,
        )
    if treatment_idx is not None or baseline_idx != 0 or treatment_names is not None:
        raise ValueError("Arm selection requires a one-hot treatment diagnostic.")

    def _silverman_bandwidth(x):
        """Estimate a stable bandwidth for bounded-kernel density overlays."""
        x = np.asarray(x, float)
        n = x.size
        if n < 2:
            return 0.04
        sd = np.std(x, ddof=1)
        iqr = np.subtract(*np.percentile(x, [75, 25]))
        s = sd if iqr <= 0 else min(sd, iqr / 1.34)
        h = 0.9 * s * n ** (-1 / 5)
        return float(max(h, 0.02))

    def _kde_reflect(x, xs, h):
        """Estimate a boundary-corrected KDE on a regular grid for large-sample stability."""
        x = np.asarray(x, float)
        xs = np.asarray(xs, float)
        if x.size == 0:
            return np.zeros_like(xs)
        if x.size < 2 or np.std(x) < 1e-8:
            mu = float(np.mean(x)) if x.size else 0.5
            h0 = max(h, 0.02)
            z = (xs - mu) / h0
            return np.exp(-0.5 * z ** 2) / (np.sqrt(2 * np.pi) * h0)

        # Build the KDE from a bounded histogram so runtime stays practical even
        # when the diagnostic payload contains hundreds of thousands of rows.
        grid_size = int(min(2048, max(512, xs.size)))
        edges = np.linspace(0.0, 1.0, grid_size + 1, dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        dx = float(edges[1] - edges[0])

        counts, _ = np.histogram(np.clip(x, 0.0, 1.0), bins=edges)
        density = counts.astype(float) / (x.size * dx)

        radius = max(1, int(np.ceil(4.0 * h / dx)))
        offsets = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-0.5 * ((offsets * dx) / h) ** 2)
        kernel /= np.sqrt(2 * np.pi) * h
        kernel *= dx

        padded = np.pad(density, pad_width=radius, mode="reflect")
        smooth = np.convolve(padded, kernel, mode="same")[radius:-radius]
        return np.interp(xs, centers, smooth, left=smooth[0], right=smooth[-1])

    def _patch_color(patches, fallback):
        """Return the first visible histogram patch color or a fallback color."""
        # Grab facecolor from the first bar; fallback to cycle color if needed
        for p in patches:
            fc = p.get_facecolor()
            if fc is not None:
                return fc  # RGBA
        return fallback

    # ------- Data -----------------------------------------------------------
    diag_resolved = _resolve_overlap_diag(diag)
    d = np.asarray(diag_resolved.d).ravel()
    m = np.asarray(diag_resolved.m_hat, dtype=float).ravel()
    if d.size != m.size:
        raise ValueError("Propensity and treatment arrays must have matching length.")
    codes_raw = getattr(diag_resolved, "cluster_codes", None)
    if codes_raw is not None:
        compact_cluster_codes(codes_raw, m.size)
    mask = np.isfinite(m) & np.isfinite(d)
    d = d[mask] > 0.5
    m = np.clip(m[mask], 0.0, 1.0)
    mt = m[d]
    mc = m[~d]
    if mt.size == 0 or mc.size == 0:
        raise ValueError("Both treated and control must have at least one observation after cleaning.")

    mtp = mt
    mcp = mc

    # ------- Figure/axes with high DPI & scaled fonts ----------------------
    rc = {
        "font.size": 11 * font_scale,
        "axes.titlesize": 13 * font_scale,
        "axes.labelsize": 12 * font_scale,
        "legend.fontsize": 10 * font_scale,
        "xtick.labelsize": 10 * font_scale,
        "ytick.labelsize": 10 * font_scale,
    }
    with mpl.rc_context(rc):
        ax_provided = ax is not None
        if not ax_provided:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure
            try:
                fig.set_dpi(dpi)
            except Exception:
                pass

        # ------- Histograms (ALWAYS [0,1]) ---------------------------------
        ht = ax.hist(mtp, bins=bins, range=(0.0, 1.0), density=True,
                     alpha=0.45, label=f"Treated (n={mt.size})",
                     edgecolor="white", linewidth=0.6,
                     color=color_t)  # None -> default color
        hc = ax.hist(mcp, bins=bins, range=(0.0, 1.0), density=True,
                     alpha=0.45, label=f"Control (n={mc.size})",
                     edgecolor="white", linewidth=0.6,
                     color=color_c)  # None -> default color

        # Determine the actual colors used (so KDE/means match the bars)
        cycle = mpl.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1"])
        used_t = color_t or _patch_color(ht[2], cycle[0])
        used_c = color_c or _patch_color(hc[2], cycle[1])

        # ------- KDE (stable NumPy implementation) -------------------------
        if kde:
            if clip:
                lo, hi = np.quantile(m, [clip[0], clip[1]])
                lo, hi = float(max(0.0, lo)), float(min(1.0, hi))
                if not (hi > lo):
                    lo, hi = 0.0, 1.0
            else:
                lo, hi = 0.0, 1.0

            xs = np.linspace(lo, hi, 800)
            h_t = _silverman_bandwidth(mtp)
            h_c = _silverman_bandwidth(mcp)
            yt = _kde_reflect(mtp, xs, h_t)
            yc = _kde_reflect(mcp, xs, h_c)

            ax.plot(xs, yt, linewidth=2.2, label="Treated (KDE)", color=used_t, antialiased=True)
            ax.plot(xs, yc, linewidth=2.2, linestyle="--", label="Control (KDE)", color=used_c, antialiased=True)

            if shade_overlap:
                y_min = np.minimum(yt, yc)
                ax.fill_between(xs, y_min, 0, alpha=0.12, color="grey", rasterized=False)

        # ------- Means ------------------------------------------------------
        ax.axvline(float(mtp.mean()), linestyle=":", linewidth=1.8, color=used_t, alpha=0.95)
        ax.axvline(float(mcp.mean()), linestyle=":", linewidth=1.8, color=used_c, alpha=0.95)

        # ------- Cosmetics --------------------------------------------------
        ax.set_xlabel(r"$m(x) = \mathbb{P}(D=1 \mid X)$")
        ax.set_ylabel("Density")
        ax.set_title("Propensity Overlap by Treatment Group")
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, linewidth=0.5, alpha=0.45)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()

        # ------- Optional save ---------------------------------------------
        if save is not None:
            ext = str(save).lower().split(".")[-1]
            _dpi = save_dpi or (300 if ext in {"png", "jpg", "jpeg", "tif", "tiff"} else dpi)
            fig.savefig(
                save, dpi=_dpi, bbox_inches="tight", pad_inches=0.1,
                transparent=transparent,
                facecolor="none" if transparent else "white"
            )

        if not ax_provided:
            plt.close(fig)

    return fig


def overlap_plot(data: CausalData | MultiCausalData, estimate: CausalEstimate | MultiCausalEstimate, **kwargs: Any) -> plt.Figure:
    """Plot fitted propensities for the treatment declared in the supplied data."""
    if is_one_hot(estimate) or is_one_hot(data):
        from ._multi_overlap_plot import overlap_plot as plot_multi_overlap
        return plot_multi_overlap(data, estimate, **kwargs)
    from .._shared import _validate_estimate_matches_data
    _validate_estimate_matches_data(data, estimate)
    return plot_m_overlap(estimate, **kwargs)
