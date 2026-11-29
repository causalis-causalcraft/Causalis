import hashlib
from io import BytesIO
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from causalis.datasets import _cache


FILENAME = "example.csv"
URL = "https://example.org/example.csv"
CONTENTS = b"treatment,outcome\n0,1\n1,2\n"
SHA256 = hashlib.sha256(CONTENTS).hexdigest()


def cached_example(cache_dir, *, download_if_missing=True):
    return _cache.cached_path(
        filename=FILENAME,
        url=URL,
        sha256=SHA256,
        cache_dir=cache_dir,
        download_if_missing=download_if_missing,
    )


def test_first_download_is_reused(tmp_path, monkeypatch):
    cache_dir = tmp_path / "datasets"
    download = Mock(return_value=BytesIO(CONTENTS))
    monkeypatch.setattr(_cache, "urlopen", download)

    path = cached_example(cache_dir)

    assert path == cache_dir / FILENAME
    assert path.read_bytes() == CONTENTS
    assert list(cache_dir.iterdir()) == [path]
    assert cached_example(cache_dir) == path
    assert cached_example(cache_dir, download_if_missing=False) == path
    download.assert_called_once()
    assert download.call_args.args[0] == URL


def test_offline_cache_miss(tmp_path, monkeypatch):
    download = Mock()
    monkeypatch.setattr(_cache, "urlopen", download)

    with pytest.raises(FileNotFoundError):
        cached_example(tmp_path, download_if_missing=False)

    download.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_offline_corrupt_cache_remains_available_for_recovery(tmp_path, monkeypatch):
    path = tmp_path / FILENAME
    path.write_bytes(b"corrupt cache")
    download = Mock()
    monkeypatch.setattr(_cache, "urlopen", download)

    with pytest.raises(ValueError):
        cached_example(tmp_path, download_if_missing=False)

    download.assert_not_called()
    assert path.read_bytes() == b"corrupt cache"


def test_successful_download_replaces_corrupt_cache(tmp_path, monkeypatch):
    path = tmp_path / FILENAME
    path.write_bytes(b"corrupt cache")
    download = Mock(return_value=BytesIO(CONTENTS))
    monkeypatch.setattr(_cache, "urlopen", download)

    assert cached_example(tmp_path) == path
    assert path.read_bytes() == CONTENTS
    assert list(tmp_path.iterdir()) == [path]
    download.assert_called_once()


@pytest.mark.parametrize("previous_contents", [None, b"corrupt cache"], ids=["missing", "corrupt"])
def test_checksum_mismatch_leaves_cache_unchanged(tmp_path, monkeypatch, previous_contents):
    path = tmp_path / FILENAME
    if previous_contents is not None:
        path.write_bytes(previous_contents)
    monkeypatch.setattr(_cache, "urlopen", Mock(return_value=BytesIO(b"unexpected contents")))

    with pytest.raises(ValueError):
        cached_example(tmp_path)

    actual = {entry.name: entry.read_bytes() for entry in tmp_path.iterdir()}
    expected = {} if previous_contents is None else {FILENAME: previous_contents}
    assert actual == expected


def test_network_failure_leaves_no_cached_file(tmp_path, monkeypatch):
    monkeypatch.setattr(_cache, "urlopen", Mock(side_effect=URLError("network unavailable")))

    with pytest.raises(OSError):
        cached_example(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / FILENAME
    path.write_bytes(b"corrupt cache")
    download = BytesIO()
    download.read = Mock(side_effect=[b"partial download", ConnectionResetError()])
    monkeypatch.setattr(_cache, "urlopen", Mock(return_value=download))

    with pytest.raises(OSError):
        cached_example(tmp_path)

    assert path.read_bytes() == b"corrupt cache"
    assert list(tmp_path.iterdir()) == [path]
