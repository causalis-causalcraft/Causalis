"""The MineThatData Hillstrom email marketing experiment."""

from os import PathLike
from pathlib import Path

import pandas as pd

from ..data_contracts import CausalData, MultiCausalData as MultiCausalData
from ._cache import cached_path


_URL = (
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/"
    "0b9b1787a33a0f67bd66dda6910b08fa67c1564d/data/hillstrom/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
_SHA256 = "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2"
_TREATMENTS = {
    "No E-Mail": "no_email",
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
}
_NUMERIC_COVARIATES = ("recency", "history", "mens", "womens", "newbie")
_CATEGORICAL_COVARIATES = {
    "zip_code": {
        "Rural": "zip_code_rural",
        "Surburban": "zip_code_suburban",
        "Urban": "zip_code_urban",
    },
    "channel": {
        "Phone": "channel_phone",
        "Web": "channel_web",
        "Multichannel": "channel_multichannel",
    },
}


def fetch_hillstrom(
    *,
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Read the 64,000-customer MineThatData experiment source table.

    See https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html.

    Parameters
    ----------
    path : path-like, optional
        Local CSV file to read directly. Bypasses the download and hash check.
    cache_dir : path-like, optional
        Directory for the downloaded file. Defaults to the user dataset cache.
    download_if_missing : bool, default True
        Allow a download on a cache miss or checksum mismatch.
    """
    if path is None:
        path = cached_path(
            filename="hillstrom.csv",
            url=_URL,
            sha256=_SHA256,
            cache_dir=cache_dir,
            download_if_missing=download_if_missing,
        )
    with Path(path).expanduser().open("rb") as source:
        return pd.read_csv(source)


def load_hillstrom(
    *,
    path: str | PathLike[str] | None = None,
    cache_dir: str | PathLike[str] | None = None,
    download_if_missing: bool = True,
) -> CausalData:
    """Return the Hillstrom site-visit experiment as one-hot ``CausalData``.

    ``no_email`` is the control for ``mens_email`` and ``womens_email``.
    ``visit`` indicates a visit within two weeks of the campaign. The
    covariates describe customer purchase history before assignment and
    include indicator columns for ZIP-code category and purchase channel.
    See :func:`fetch_hillstrom` for file and cache options.
    """
    raw = fetch_hillstrom(path=path, cache_dir=cache_dir, download_if_missing=download_if_missing)
    numeric_columns = ["visit", *_NUMERIC_COVARIATES]
    encodings = {"segment": _TREATMENTS, **_CATEGORICAL_COVARIATES}
    missing = sorted(set(numeric_columns + list(encodings)).difference(raw.columns))
    if missing:
        raise ValueError(f"Hillstrom source is missing required columns: {', '.join(missing)}")
    if not raw["visit"].isin([0, 1]).all():
        raise ValueError("Hillstrom visit must use codes 0 and 1.")

    frame = raw[numeric_columns].copy()
    for source_column, labels in encodings.items():
        if not raw[source_column].isin(labels).all():
            raise ValueError(f"Hillstrom {source_column} must use labels {', '.join(labels)}.")
        for label, column_name in labels.items():
            frame[column_name] = raw[source_column].eq(label)

    return CausalData.from_df(
        frame,
        outcome="visit",
        treatment_names=list(_TREATMENTS.values()),
        confounders=[
            *_NUMERIC_COVARIATES,
            *(column for labels in _CATEGORICAL_COVARIATES.values() for column in labels.values()),
        ],
        control_treatment="no_email",
    )
