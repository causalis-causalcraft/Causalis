"""The 1991 SIPP 401(k) replication dataset."""

from os import PathLike
from pathlib import Path

import pandas as pd

from ..data_contracts import CausalData
from ._cache import cached_path


_URL = (
    "https://raw.githubusercontent.com/VC2015/DMLonGitHub/"
    "b91cbf96c01eccd73367fbd6601ecdd7aa78403b/sipp1991.dta"
)
_SHA256 = "1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2"
_COVARIATES = ("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")


def fetch_401k(
    *,
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Read the source Stata table for the 401(k) example in Chernozhukov et al. (2018).

    The replication file has 9,915 rows and retains both eligibility (``e401``)
    and participation (``p401``). Stata value labels are read as numeric codes.
    See https://doi.org/10.1111/ectj.12097.

    Parameters
    ----------
    path : path-like, optional
        Local Stata file to read directly. Bypasses the download and hash check.
    cache_dir : path-like, optional
        Directory for the downloaded file. Defaults to the user dataset cache.
    download_if_missing : bool, default True
        Allow a download on a cache miss or checksum mismatch.
    """
    if path is None:
        path = cached_path(
            filename="sipp1991.dta",
            url=_URL,
            sha256=_SHA256,
            cache_dir=cache_dir,
            download_if_missing=download_if_missing,
        )
    with Path(path).expanduser().open("rb") as source:
        return pd.read_stata(source, convert_categoricals=False)


def load_401k_eligibility(
    *,
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> CausalData:
    """Return the 401(k) eligibility sample as ``CausalData``.

    Treatment is ``e401`` (eligibility), the outcome is ``net_tfa`` (net total
    financial assets), and the covariates are the nine controls in the published
    example. See :func:`fetch_401k` for file and cache options.
    """
    df = fetch_401k(path=path, cache_dir=cache_dir, download_if_missing=download_if_missing)
    return CausalData.from_df(
        df,
        treatment="e401",
        outcome="net_tfa",
        confounders=list(_COVARIATES),
    )
