"""Offline checks for the public empirical dataset loaders."""

from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.datasets import (
    fetch_401k,
    fetch_hillstrom,
    fetch_pennsylvania_bonus,
    load_401k_eligibility,
    load_hillstrom,
    load_pennsylvania_bonus,
)
from causalis.datasets import _401k, _cache, _hillstrom, _pennsylvania_bonus


@pytest.fixture
def sipp_file(tmp_path):
    frame = pd.DataFrame(
        {
            "nifa": [40, 130, 20, 200, 17, 26, 1, 36],
            "net_tfa": [42, 130, -3, 300, 27, 28, 2, 37],
            "tw": [45, 135, 2, 331, 36, 37, 15, 40],
            "age": [35, 24, 27, 60, 30, 42, 31, 38],
            "inc": [50, 17, 29, 80, 27, 55, 21, 37],
            "fsize": [2, 1, 3, 2, 4, 3, 5, 1],
            "educ": [16, 12, 12, 18, 10, 13, 12, 16],
            "db": [0, 0, 0, 1, 0, 1, 0, 1],
            "marr": [0, 0, 1, 1, 1, 1, 0, 0],
            "twoearn": [0, 0, 1, 1, 0, 1, 0, 0],
            "e401": [1, 0, 1, 1, 0, 1, 0, 0],
            "p401": [1, 0, 0, 1, 0, 0, 0, 0],
            "pira": [0, 1, 0, 1, 0, 0, 1, 1],
            "hown": [1, 0, 0, 1, 0, 1, 0, 0],
        },
        dtype="int32",
    )
    path = tmp_path / "sipp1991.dta"
    frame.to_stata(path, write_index=False, value_labels={"e401": {0: "No", 1: "Yes"}})
    return path, frame


@pytest.fixture
def pennsylvania_file(tmp_path):
    frame = pd.DataFrame(
        {
            "abdt": range(10800, 10812),
            "tg": [0, 4, 6, 0, 4, 0, 4, 2, 0, 4, 0, 1],
            "inuidur1": [1, 2, 35, 8, 10, 7, 16, 30, 3, 4, 12, 43],
            "inuidur2": [2, 3, 36, 9, 11, 8, 17, 31, 4, 5, 13, 44],
            "female": [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
            "black": [0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0],
            "hispanic": [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
            "othrace": [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
            "dep": [0, 1, 0, 2, 0, 1, 2, 0, 2, 0, 1, 2],
            "recall": [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1],
            "agelt35": [1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1],
            "agegt54": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
            "durable": [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0],
            "nondurable": [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1],
            "lusd": [1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
            "husd": [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
            "muld": [0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0],
        }
    )
    quarters = np.array([1, 2, 3, 3, 4, 5, 6, 1, 2, 3, 4, 5])
    for quarter in range(1, 7):
        frame.insert(8 + quarter, f"q{quarter}", (quarters == quarter).astype(int))

    path = tmp_path / "penn_jae.dat"
    lines = ["  ".join(frame.columns)]
    for row in frame.itertuples(index=False, name=None):
        lines.append("\t ".join(map(str, row)))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path, frame


@pytest.fixture
def hillstrom_file(tmp_path):
    frame = pd.DataFrame(
        {
            "recency": [4, 8, 2, 3, 1, 9, 4, 7, 3],
            "history_segment": ["1) $0 - $100"] * 9,
            "history": [30.5, 55.25, 33.3, 81.1, 73.8, 42.0, 56.8, 32.2, 74.1],
            "mens": [1, 1, 0, 1, 0, 1, 1, 0, 0],
            "womens": [0, 1, 1, 0, 1, 1, 0, 1, 1],
            "zip_code": ["Rural", "Surburban", "Urban", "Urban", "Rural", "Surburban",
                         "Urban", "Surburban", "Rural"],
            "newbie": [1, 0, 0, 1, 0, 0, 0, 0, 1],
            "channel": ["Phone", "Web", "Multichannel", "Web", "Multichannel", "Phone",
                        "Phone", "Multichannel", "Web"],
            "segment": ["No E-Mail", "Mens E-Mail", "Womens E-Mail", "No E-Mail",
                        "Mens E-Mail", "Womens E-Mail", "Mens E-Mail", "No E-Mail", "Womens E-Mail"],
            "visit": [1, 0, 1, 0, 0, 0, 1, 0, 1],
            "conversion": [0, 0, 1, 0, 0, 0, 0, 0, 0],
            "spend": [0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    path = tmp_path / "hillstrom.csv"
    frame.to_csv(path, index=False)
    return path, frame


def test_401k_local_file_preserves_raw_data_and_assigns_eligibility(sipp_file):
    path, expected = sipp_file
    original_file = path.read_bytes()

    raw = fetch_401k(path=path, download_if_missing=False)
    data = load_401k_eligibility(path=path, download_if_missing=False)

    pd.testing.assert_frame_equal(raw, expected)
    assert isinstance(data, CausalData)
    assert data.treatment_name == "e401"
    assert data.outcome_name == "net_tfa"
    assert data.confounders_names == [
        "age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown",
    ]
    pd.testing.assert_frame_equal(
        data.df, expected[["net_tfa", "e401", *data.confounders_names]].astype({"e401": "int8"})
    )
    assert path.read_bytes() == original_file


def test_pennsylvania_local_file_preserves_raw_data_and_prepares_binary_arms(pennsylvania_file):
    path, expected = pennsylvania_file
    original_file = path.read_bytes()

    raw = fetch_pennsylvania_bonus(path=path, download_if_missing=False)
    data = load_pennsylvania_bonus(path=path, download_if_missing=False)

    pd.testing.assert_frame_equal(raw, expected, check_dtype=False)
    assert isinstance(data, CausalData)
    assert data.treatment_name == "tg"
    assert data.outcome_name == "log_inuidur1"
    assert data.confounders_names == [
        "female", "black", "othrace", "dep1", "dep2", "q2", "q3", "q4", "q5", "q6",
        "agelt35", "agegt54", "durable", "lusd", "husd",
    ]

    selected = expected.loc[expected["tg"].isin([0, 4])].reset_index(drop=True)
    selected["tg"] = selected["tg"].eq(4).astype("int8")
    selected["log_inuidur1"] = np.log(selected["inuidur1"])
    selected["dep1"] = selected["dep"].eq(1).astype("int8")
    selected["dep2"] = selected["dep"].eq(2).astype("int8")
    pd.testing.assert_frame_equal(
        data.df.reset_index(drop=True),
        selected[["log_inuidur1", "tg", *data.confounders_names]],
        check_dtype=False,
    )
    assert path.read_bytes() == original_file


def test_pennsylvania_rejects_unrecognized_variant(pennsylvania_file):
    path, _ = pennsylvania_file

    with pytest.raises(ValueError, match="variant"):
        load_pennsylvania_bonus(path=path, variant="unrecognized", download_if_missing=False)


def test_hillstrom_imports_remain_compatible():
    assert _hillstrom.MultiCausalData is MultiCausalData
    assert _hillstrom.fetch_hillstrom is fetch_hillstrom
    assert _hillstrom.load_hillstrom is load_hillstrom


def test_hillstrom_local_file_preserves_raw_data_and_prepares_three_arms(hillstrom_file):
    path, expected = hillstrom_file
    original_file = path.read_bytes()

    raw = fetch_hillstrom(path=path, download_if_missing=False)
    data = load_hillstrom(path=path, download_if_missing=False)

    pd.testing.assert_frame_equal(raw, expected)
    assert isinstance(data, CausalData)
    assert data.outcome_name == "visit"
    pd.testing.assert_series_equal(data.outcome, expected["visit"])
    assert data.control_treatment == "no_email"
    assert data.treatment_names == ["no_email", "mens_email", "womens_email"]
    assert data.confounders_names == [
        "recency", "history", "mens", "womens", "newbie", "zip_code_rural", "zip_code_suburban",
        "zip_code_urban", "channel_phone", "channel_web", "channel_multichannel",
    ]
    indicators = {
        "no_email": expected["segment"].eq("No E-Mail"),
        "mens_email": expected["segment"].eq("Mens E-Mail"),
        "womens_email": expected["segment"].eq("Womens E-Mail"),
        "zip_code_rural": expected["zip_code"].eq("Rural"),
        "zip_code_suburban": expected["zip_code"].eq("Surburban"),
        "zip_code_urban": expected["zip_code"].eq("Urban"),
        "channel_phone": expected["channel"].eq("Phone"),
        "channel_web": expected["channel"].eq("Web"),
        "channel_multichannel": expected["channel"].eq("Multichannel"),
    }
    encoded = expected.assign(**indicators).astype(dict.fromkeys(indicators, "int8"))
    pd.testing.assert_frame_equal(data.treatments, encoded[data.treatment_names])
    pd.testing.assert_frame_equal(data.df, encoded[["visit", *data.treatment_names, *data.confounders_names]])
    assert path.read_bytes() == original_file


def test_hillstrom_rejects_unrecognized_assignment(hillstrom_file):
    path, frame = hillstrom_file
    frame.loc[0, "segment"] = "Unknown"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Hillstrom segment"):
        load_hillstrom(path=path, download_if_missing=False)


@pytest.mark.parametrize(
    ("fetch", "module", "source_fixture"),
    [
        (fetch_401k, _401k, "sipp_file"),
        (fetch_hillstrom, _hillstrom, "hillstrom_file"),
        (fetch_pennsylvania_bonus, _pennsylvania_bonus, "pennsylvania_file"),
    ],
)
def test_fetch_downloads_source_and_reuses_cache_offline(
    fetch, module, source_fixture, request, tmp_path, monkeypatch
):
    source_path, expected = request.getfixturevalue(source_fixture)
    payload = source_path.read_bytes()
    download = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(module, "_SHA256", sha256(payload).hexdigest())
    monkeypatch.setattr(_cache, "urlopen", download)
    cache_dir = tmp_path / "cache"

    downloaded = fetch(cache_dir=cache_dir)
    cached = fetch(cache_dir=cache_dir, download_if_missing=False)

    pd.testing.assert_frame_equal(downloaded, expected, check_dtype=False)
    pd.testing.assert_frame_equal(cached, downloaded)
    assert (cache_dir / source_path.name).read_bytes() == payload
    download.assert_called_once()
    assert download.call_args.args[0] == module._URL


@pytest.mark.parametrize("fetch", [fetch_401k, fetch_hillstrom, fetch_pennsylvania_bonus])
def test_local_path_does_not_accept_download_urls(fetch, monkeypatch):
    download = Mock(side_effect=AssertionError("A local file read must not download data"))
    monkeypatch.setattr("urllib.request.urlopen", download)
    monkeypatch.setattr(_cache, "urlopen", download)

    with pytest.raises(OSError):
        fetch(path="https://example.invalid/dataset", download_if_missing=False)

    download.assert_not_called()
