"""The Pennsylvania Reemployment Bonus replication dataset."""

from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ..data_contracts import CausalData
from ._cache import cached_path


_URL = (
    "https://raw.githubusercontent.com/VC2015/DMLonGitHub/"
    "b91cbf96c01eccd73367fbd6601ecdd7aa78403b/penn_jae.dat"
)
_SHA256 = "bf209368d6103cd8e54b734d32e23e3c3d7475ebbdecfac83769d36be6c0e71a"
_COVARIATES = (
    "female", "black", "othrace", "dep1", "dep2", "q2", "q3", "q4", "q5", "q6",
    "agelt35", "agegt54", "durable", "lusd", "husd",
)


def fetch_pennsylvania_bonus(
    *,
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Read the Pennsylvania Reemployment Bonus experiment source table.

    The whitespace-delimited replication file has 13,913 rows, with the original
    group codes (``tg``) and unemployment duration in weeks (``inuidur1``).
    See https://doi.org/10.15456/jae.2022314.0707325379.

    Parameters
    ----------
    path : path-like, optional
        Local source file to read directly. Bypasses the download and hash check.
    cache_dir : path-like, optional
        Directory for the downloaded file. Defaults to the user dataset cache.
    download_if_missing : bool, default True
        Allow a download on a cache miss or checksum mismatch.
    """
    if path is None:
        path = cached_path(
            filename="penn_jae.dat",
            url=_URL,
            sha256=_SHA256,
            cache_dir=cache_dir,
            download_if_missing=download_if_missing,
        )
    with Path(path).expanduser().open("rb") as source:
        return pd.read_csv(source, sep=r"\s+")


def load_pennsylvania_bonus(
    *,
    variant: Literal["0_vs_4"] = "0_vs_4",
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> CausalData:
    """Return the Pennsylvania Bonus comparison of source groups 0 and 4.

    The ``0_vs_4`` variant selects 5,099 rows from the replication file and
    recodes group 4 as ``tg=1``. The outcome ``log_inuidur1`` is the natural
    logarithm of unemployment duration in weeks. Dependents are encoded as
    indicators for one (``dep1``) and two or more (``dep2``), with zero as the
    reference level. See :func:`fetch_pennsylvania_bonus` for file and cache
    options.
    """
    if variant != "0_vs_4":
        raise ValueError(f"Unknown Pennsylvania Bonus variant {variant!r}. Expected '0_vs_4'.")

    raw = fetch_pennsylvania_bonus(path=path, cache_dir=cache_dir, download_if_missing=download_if_missing)
    required = {"tg", "inuidur1", "dep", *_COVARIATES} - {"dep1", "dep2"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Pennsylvania Bonus source is missing required columns: {', '.join(missing)}")

    df = raw.loc[raw["tg"].isin([0, 4])].copy()
    duration = pd.to_numeric(df["inuidur1"], errors="coerce")
    if not (np.isfinite(duration) & duration.gt(0)).all():
        raise ValueError("Pennsylvania Bonus inuidur1 must be finite and positive in groups 0 and 4.")
    if not df["dep"].isin([0, 1, 2]).all():
        raise ValueError("Pennsylvania Bonus dep must use codes 0, 1, and 2 in groups 0 and 4.")

    df["tg"] = df["tg"].eq(4)
    df["log_inuidur1"] = np.log(duration)
    df["dep1"] = df["dep"].eq(1)
    df["dep2"] = df["dep"].eq(2)
    return CausalData.from_df(
        df,
        treatment="tg",
        outcome="log_inuidur1",
        confounders=list(_COVARIATES),
    )
