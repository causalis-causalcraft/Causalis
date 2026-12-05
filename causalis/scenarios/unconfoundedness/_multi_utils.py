"""Shared numeric helpers for multi-treatment IRM models."""
from __future__ import annotations

import warnings

import numpy as np
from ._utils import _safe_is_classifier


def _is_binary(values: np.ndarray) -> bool:
    """Check if an array contains only binary values (0 and 1)."""
    uniq = np.unique(values)
    if uniq.size == 0:
        return False
    return np.all(np.isin(uniq, np.array([0, 1], dtype=float)))


def _predict_propensity_matrix(model, X: np.ndarray, n_treatments: int) -> np.ndarray:
    """Predict propensity matrix P(D=k|X) with aligned treatment columns."""
    if not _safe_is_classifier(model) or not hasattr(model, "predict_proba"):
        raise ValueError("ml_m must be a probabilistic classifier exposing predict_proba().")

    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.ndim != 2:
        raise ValueError(
            f"ml_m.predict_proba() must return 2D array (n, K). Got shape {proba.shape}."
        )

    n = X.shape[0]
    classes = getattr(model, "classes_", None)
    if classes is None:
        if proba.shape[1] != n_treatments:
            raise ValueError(
                f"ml_m returned {proba.shape[1]} probability columns, expected {n_treatments}."
            )
        out = proba.copy()
    else:
        classes = np.asarray(classes)
        if classes.ndim != 1:
            raise ValueError("ml_m.classes_ must be a 1D array.")
        out = np.zeros((n, n_treatments), dtype=float)
        seen = set()
        for j, cls in enumerate(classes):
            if not np.isfinite(cls):
                raise ValueError("ml_m.classes_ contains non-finite labels.")
            cls_int = int(cls)
            if cls_int != cls:
                raise ValueError("ml_m.classes_ must contain integer treatment labels 0..K-1.")
            if cls_int < 0 or cls_int >= n_treatments:
                raise ValueError(
                    f"ml_m.classes_ contains out-of-range label {cls_int}; expected 0..{n_treatments - 1}."
                )
            out[:, cls_int] = proba[:, j]
            seen.add(cls_int)
        missing = [k for k in range(n_treatments) if k not in seen]
        if missing:
            raise RuntimeError(
                "A cross-fitting training fold is missing treatment classes "
                f"{missing}. Reduce n_folds or increase sample size."
            )

    if not np.all(np.isfinite(out)):
        raise ValueError("Propensity predictions must be finite.")
    if np.any((out < -1e-12) | (out > 1.0 + 1e-12)):
        warnings.warn(
            "Propensity model produced values outside [0, 1]. "
            "Values are clipped and renormalized row-wise.",
            RuntimeWarning,
        )
    np.clip(out, 0.0, 1.0, out=out)
    row_sums = out.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 1e-12):
        raise RuntimeError("Propensity predictions contain rows with zero total probability.")
    if np.any(np.abs(row_sums - 1.0) > 1e-6):
        warnings.warn(
            "Propensity probabilities do not sum to 1. Values are renormalized row-wise.",
            RuntimeWarning,
        )
    out /= row_sums
    return out


def _rescale_probability_rows(p: np.ndarray) -> np.ndarray:
    """Divide each row of an owned probability matrix by its total in place."""
    row_sums = p.sum(axis=1, keepdims=True)
    if np.any(np.isfinite(row_sums) & (row_sums <= 1e-12)):
        raise RuntimeError("Propensity matrix contains rows with zero total probability.")
    safe_sums = np.where(np.isfinite(row_sums) & (row_sums > 1e-12), row_sums, 1.0)
    p /= safe_sums
    return p


def _normalize_rows_to_simplex(p: np.ndarray) -> np.ndarray:
    """Return an independent, row-normalized probability matrix."""
    p = np.maximum(np.asarray(p, dtype=float), 0.0)
    return _rescale_probability_rows(p)


def _trim_multiclass_propensity(p: np.ndarray, thr: float) -> np.ndarray:
    """Project probabilities onto the simplex with each component at least thr."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"Propensity matrix must be 2D (n, K). Got shape {p.shape}.")
    n_treatments = p.shape[1]
    if n_treatments < 2:
        raise ValueError("Need at least 2 treatment columns for multiclass propensity.")

    thr = float(thr)
    if not np.isfinite(thr) or not (0.0 <= thr < (1.0 / n_treatments)):
        raise ValueError(
            f"trimming_threshold must be finite and in [0, 1/K) for K={n_treatments}; got {thr}."
        )

    p_simplex = _normalize_rows_to_simplex(p)
    if thr == 0.0:
        if np.any((p_simplex <= 0.0) | (p_simplex >= 1.0)):
            raise ValueError(
                "Effective propensities must lie strictly between zero and one. "
                "Use a positive overlap threshold for boundary predictions."
            )
        return p_simplex
    affected = np.any(p_simplex < thr, axis=1) & np.all(np.isfinite(p_simplex), axis=1)
    if np.any(affected):
        # The projection has q_k = max(p_k - shift, thr). Find the free
        # components in descending order, using their required total mass.
        rows = p_simplex[affected]
        descending = np.sort(rows, axis=1)[:, ::-1] - thr
        ranks = np.arange(1, n_treatments + 1)
        shifts = (np.cumsum(descending, axis=1) - (1.0 - n_treatments * thr)) / ranks
        free = np.sum(descending > shifts, axis=1)
        shift = shifts[np.arange(len(rows)), free - 1]
        p_simplex[affected] = np.maximum(rows - shift[:, None], thr)
    return p_simplex


def _normalize_multiclass_ipw_terms(
    d: np.ndarray,
    m_hat: np.ndarray,
    *,
    normalize_ipw: bool,
) -> np.ndarray:
    """Return d_k / m_k with optional Hajek column normalization."""
    h = np.divide(d, m_hat, dtype=float, casting="unsafe")
    if normalize_ipw:
        h_mean = h.mean(axis=0, keepdims=True)
        h /= np.where(h_mean != 0.0, h_mean, 1.0)
    return h
