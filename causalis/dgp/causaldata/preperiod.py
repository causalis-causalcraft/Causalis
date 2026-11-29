from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple
import numpy as np
import pandas as pd

CorrMethod = Literal["pearson", "spearman"]
Transform = Literal["none", "log1p", "rank"]

def _apply_transform(x: np.ndarray, transform: Transform) -> np.ndarray:
    x = np.asarray(x, float)
    if transform == "none":
        return x
    if transform == "log1p":
        return np.log1p(np.clip(x, 0.0, None))
    if transform == "rank":
        return pd.Series(x).rank(method="average").to_numpy(dtype=float)
    raise ValueError("transform must be one of: 'none','log1p','rank'.")

def _winsorize(x: np.ndarray, q: Optional[float]) -> np.ndarray:
    if q is None:
        return x
    q = float(q)
    if not (0.5 < q <= 1.0):
        raise ValueError("winsor_q must be in (0.5, 1.0].")
    hi = np.quantile(x, q)
    lo = np.quantile(x, 1.0 - q)
    return np.clip(x, lo, hi)

def _corr(a: np.ndarray, b: np.ndarray, method: CorrMethod) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    if method == "pearson":
        return float(np.corrcoef(a, b)[0, 1])
    if method == "spearman":
        ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
        rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
        sa = np.std(ra)
        sb = np.std(rb)
        if sa < 1e-12 or sb < 1e-12:
            return 0.0
        return float(np.corrcoef(ra, rb)[0, 1])
    raise ValueError("method must be 'pearson' or 'spearman'.")

def corr_on_scale(
    y_pre: np.ndarray,
    y_post: np.ndarray,
    *,
    transform: Transform = "log1p",
    winsor_q: Optional[float] = 0.999,
    method: CorrMethod = "pearson",
) -> float:
    a = _apply_transform(y_pre, transform)
    b = _apply_transform(y_post, transform)
    a = _winsorize(a, winsor_q)
    b = _winsorize(b, winsor_q)
    return _corr(a, b, method)

@dataclass(frozen=True)
class PreCorrSpec:
    target_corr: float = 0.7
    transform: Transform = "log1p"
    winsor_q: Optional[float] = 0.999
    method: CorrMethod = "pearson"
    # noise calibration
    sigma_lo: float = 0.0
    sigma_hi: float = 50.0
    sigma_tol: float = 1e-3
    max_iter: int = 40

def calibrate_sigma_for_target_corr(
    y_pre_base: np.ndarray,
    y_post: np.ndarray,
    rng: np.random.Generator,
    spec: PreCorrSpec,
    *,
    noise: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Find sigma such that Corr(T(y_pre_base + sigma*eps), T(y_post)) ~ target_corr.
    Returns (sigma, achieved_corr).
    """
    target = float(spec.target_corr)
    if not (0.0 <= target < 1.0):
        raise ValueError("target_corr must be in [0,1).")

    y_pre_base = np.asarray(y_pre_base, float)
    y_post = np.asarray(y_post, float)

    if y_pre_base.ndim != 1 or y_post.shape != y_pre_base.shape or not y_pre_base.size:
        raise ValueError("Calibration requires matching, nonempty one-dimensional arrays.")
    if noise is None:
        eps = rng.normal(size=y_pre_base.shape[0])
    else:
        eps = np.asarray(noise, float)
        if eps.shape != y_pre_base.shape:
            raise ValueError("noise must have same shape as y_pre_base.")

    def c(sigma: float) -> float:
        return corr_on_scale(
            y_pre_base + float(sigma) * eps,
            y_post,
            transform=spec.transform,
            winsor_q=spec.winsor_q,
            method=spec.method
        )

    lo, hi = float(spec.sigma_lo), float(spec.sigma_hi)
    if not (0 <= lo < hi and np.isfinite(hi)):
        raise ValueError("sigma bounds must satisfy 0 <= sigma_lo < sigma_hi < infinity.")
    clo = c(lo)
    if clo <= target:
        return lo, clo
    chi = c(hi)
    if chi >= target:
        # extend hi if needed (rare if hi is large)
        for mult in (2.0, 5.0, 10.0):
            hi2 = hi * mult
            chi2 = c(hi2)
            if chi2 < target:
                hi, chi = hi2, chi2
                break
        else:
            return hi2, chi2

    for _ in range(int(spec.max_iter)):
        mid = 0.5 * (lo + hi)
        cmid = c(mid)
        if abs(cmid - target) <= spec.sigma_tol:
            return mid, cmid
        if cmid > target:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return mid, c(mid)

def add_preperiod_covariate(
    df: pd.DataFrame,
    y_col: str,
    d_col: str,
    pre_name: str,
    base_builder: Callable[[pd.DataFrame], np.ndarray],
    spec: PreCorrSpec,
    rng: np.random.Generator,
    mask: Optional[np.ndarray] = None,
    *,
    calibration: Optional[tuple[np.ndarray, np.ndarray]] = None,
    calibration_rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Add a measurement whose noise scale is calibrated to a target correlation.

    With `calibration=(pilot_base, pilot_control_outcomes)`, only the pilot
    determines the scale. `base_builder` supplies the experimental baseline
    signal. The experimental control outcomes and optional control mask are
    used solely to report the realized correlation. All dataset generators
    use this mode.

    Omitting the pilot performs retrospective, in-sample calibration on the
    masked rows of `df` (controls by default). This mode uses post-treatment
    data and creates a descriptive covariate for that realized dataset.
    `df.attrs["preperiod"]` records the calibration mode, target, calibration
    and realized correlations for each measurement.
    """
    if pre_name in df.columns:
        raise ValueError(f"pre_name='{pre_name}' collides with an existing generated column.")
    if mask is None:
        mask = df[d_col].to_numpy() == 0
    base = np.asarray(base_builder(df), dtype=float)
    noise = rng.standard_normal(len(df))
    if calibration_rng is None:
        calibration_rng = rng
    if calibration is None:
        mode = "retrospective"
        pilot_base = base[mask]
        pilot_outcome = df.loc[mask, y_col].to_numpy()
        pilot_noise = noise[mask]
    else:
        mode = "independent_pilot"
        pilot_base, pilot_outcome = calibration
        pilot_noise = calibration_rng.standard_normal(len(pilot_base))
    settings = dict(transform=spec.transform, winsor_q=spec.winsor_q, method=spec.method)
    sigma, pilot_corr = calibrate_sigma_for_target_corr(
        pilot_base, pilot_outcome, calibration_rng, spec, noise=pilot_noise
    )
    if spec.target_corr == 0 or np.ptp(pilot_base) == 0:
        # No prognostic signal requested or available.
        df[pre_name] = noise
        sigma = None
        pilot_corr = corr_on_scale(pilot_noise, pilot_outcome, **settings)
    else:
        df[pre_name] = base + sigma * noise
    pre = df.loc[mask, pre_name].to_numpy()
    post = df.loc[mask, y_col].to_numpy()
    realized = None
    if len(pre) >= 2 and np.ptp(pre) > 0 and np.ptp(post) > 0:
        realized = corr_on_scale(pre, post, **settings)
    df.attrs.setdefault("preperiod", {})[pre_name] = {
        "mode": mode,
        "target_corr": spec.target_corr,
        "pilot_corr": pilot_corr,
        "control_corr": realized,
        "pilot_target_attained": bool(abs(pilot_corr - spec.target_corr) <= spec.sigma_tol),
        "sigma": sigma,
        "pilot_size": len(pilot_base),
        **settings,
    }
    return df
