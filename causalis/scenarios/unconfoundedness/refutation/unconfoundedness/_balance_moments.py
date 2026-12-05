"""Covariate balance calculations shared by binary and one-hot IRM."""

import numpy as np


def _validate_fitted_propensity(m_hat: np.ndarray) -> None:
    """Balance uses the effective probabilities already chosen by the estimator."""
    if not np.all((m_hat > 0) & (m_hat < 1)):
        raise ValueError("Fitted propensity scores for balance must lie strictly between zero and one.")


def _feature_scale(x: np.ndarray) -> np.ndarray:
    """Choose one power of two per covariate so squaring is safe in either arm."""
    magnitude = np.maximum(np.abs(x.min(axis=0)), np.abs(x.max(axis=0)))
    _, exponent = np.frexp(magnitude)
    return np.ldexp(1.0, exponent - 1)


def _smd_from_moments(
    *,
    mu_a: np.ndarray,
    var_a: np.ndarray,
    mu_b: np.ndarray,
    var_b: np.ndarray,
) -> np.ndarray:
    p = mu_a.shape[0]
    s_pool = np.sqrt(0.5 * (np.maximum(var_a, 0.0) + np.maximum(var_b, 0.0)))
    diff = np.abs(mu_a - mu_b)

    out = np.full(p, np.nan, dtype=float)
    np.divide(diff, s_pool, out=out, where=s_pool > 0.0)
    out[(s_pool == 0.0) & (diff == 0.0)] = 0.0
    out[(s_pool == 0.0) & (diff > 0.0)] = np.inf
    return out


# Bound the observation-by-feature scratch buffer independently of sample size.
_MOMENT_WORK_BYTES = 8 * 1024 * 1024


def _weighted_moments(
    x: np.ndarray, weights: np.ndarray, total: float, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted moments of x / scale, with a bounded observation-by-feature buffer."""
    n, p = x.shape
    block_rows = min(n, max(1, _MOMENT_WORK_BYTES // (8 * max(p, 1))))
    scratch = np.empty((block_rows, p), dtype=float, order="F" if x.flags.f_contiguous else "C")
    mean = np.zeros(p, dtype=float)
    # Shifting also avoids cancellation for large-offset covariates.
    # A row with positive weight also makes group-constant columns exact.
    origin = x[np.argmax(weights)] / scale
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        block = scratch[:stop - start]
        np.divide(x[start:stop], scale, out=block)
        block -= origin
        mean += np.einsum("i,ij->j", weights[start:stop], block)
    mean /= total
    mean += origin

    variance = np.zeros(p, dtype=float)
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        block = scratch[:stop - start]
        np.divide(x[start:stop], scale, out=block)
        block -= mean
        np.square(block, out=block)
        variance += np.einsum("i,ij->j", weights[start:stop], block)
    variance /= total
    return mean, variance
