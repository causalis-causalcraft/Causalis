"""Compact native feature importances from cross-fitted nuisance learners."""

from typing import Any, Dict, List, Optional

import numpy as np


def _coerce_native_feature_importance(
    values: Any,
    *,
    n_features: int,
) -> Optional[np.ndarray]:
    """Convert a native importance payload into a normalized vector."""
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None

    if arr.ndim == 0:
        return None

    if arr.ndim == 1:
        vector = arr
    elif arr.shape[-1] == n_features:
        vector = np.mean(np.abs(arr), axis=tuple(range(arr.ndim - 1)))
    elif arr.shape[0] == n_features:
        vector = np.mean(np.abs(arr), axis=tuple(range(1, arr.ndim)))
    else:
        return None

    vector = np.asarray(vector, dtype=float).ravel()
    if vector.size != n_features:
        return None

    vector = np.where(np.isfinite(vector), np.abs(vector), 0.0)
    total = float(np.sum(vector))
    if total > 0.0:
        vector = vector / total
    return vector.astype(float, copy=False)


def _extract_native_feature_importance(
    estimator: Any,
    *,
    n_features: int,
) -> Optional[np.ndarray]:
    """Extract normalized native feature importance from a fitted estimator."""
    candidates: List[Any] = []

    if hasattr(estimator, "get_feature_importance"):
        try:
            candidates.append(estimator.get_feature_importance())
        except Exception:
            pass

    if hasattr(estimator, "feature_importances_"):
        candidates.append(getattr(estimator, "feature_importances_", None))

    if hasattr(estimator, "coef_"):
        candidates.append(getattr(estimator, "coef_", None))

    for candidate in candidates:
        importance = _coerce_native_feature_importance(
            candidate,
            n_features=n_features,
        )
        if importance is not None:
            return importance
    return None


def _summarize_fold_feature_importances(
    feature_names: list[str],
    keys: list[str],
    fold_importances: List[Optional[Dict[str, Optional[np.ndarray]]]],
    *,
    n_features: int,
) -> Dict[str, Any]:
    """Aggregate fold-level native importances into compact diagnostics."""
    if len(feature_names) != n_features:
        feature_names = [f"x{j + 1}" for j in range(n_features)]

    nuisances: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        values = [
            np.asarray(payload[key], dtype=float).ravel()
            for payload in fold_importances
            if payload is not None
            and payload.get(key) is not None
            and np.asarray(payload[key]).size == n_features
        ]
        if values:
            stacked = np.vstack(values)
            nuisances[key] = {
                "available": True,
                "mean": np.mean(stacked, axis=0),
                "std": (
                    np.std(stacked, axis=0, ddof=1)
                    if stacked.shape[0] > 1
                    else np.zeros(n_features)
                ),
                "n_folds": int(stacked.shape[0]),
            }
        else:
            nuisances[key] = {
                "available": False,
                "mean": None,
                "std": None,
                "n_folds": 0,
            }

    return {
        "method": "native",
        "feature_names": feature_names,
        "n_features": int(n_features),
        "n_folds": int(len(fold_importances)),
        "nuisances": nuisances,
    }
