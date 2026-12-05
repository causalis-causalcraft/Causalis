"""Panel selection and layout for multiclass diagnostic figures."""

import matplotlib.pyplot as plt
import numpy as np


def selected_arms(selection, n_arms, *, include_control):
    start = 0 if include_control else 1
    if selection is None:
        return list(range(start, n_arms))
    indices = selection if isinstance(selection, (list, tuple)) else [selection]
    if not indices or any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
        or not start <= k < n_arms for k in indices
    ):
        raise ValueError(f"treatment_idx must select indices from {start} through {n_arms - 1}.")
    if len(set(indices)) != len(indices):
        raise ValueError("treatment_idx must contain distinct indices.")
    return indices


def arm_grid(count, *, figsize, dpi, panel_width, panel_height):
    cols = min(count, 3)
    rows = (count + cols - 1) // cols
    fig, grid = plt.subplots(rows, cols, squeeze=False, dpi=dpi,
                            figsize=figsize or (cols * panel_width, rows * panel_height))
    axes = list(grid.flat)
    for ax in axes[count:]:
        ax.remove()
    return fig, axes[:count]


def finish_figure(fig, save, save_dpi, dpi, transparent, *, close=True):
    fig.tight_layout()
    if save is not None:
        ext = str(save).lower().rsplit(".", 1)[-1]
        effective = save_dpi or (300 if ext in {"png", "jpg", "jpeg", "tif", "tiff"} else dpi)
        fig.savefig(save, dpi=effective, bbox_inches="tight", pad_inches=0.1, transparent=transparent,
                    facecolor="none" if transparent else "white")
    if close:
        plt.close(fig)
    return fig
