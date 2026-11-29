"""Download and verify dataset files on demand."""

from __future__ import annotations

import hashlib
import os
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


_CHUNK_SIZE = 128 * 1024
_DOWNLOAD_TIMEOUT = 30


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def cached_path(
    *,
    filename: str,
    url: str,
    sha256: str,
    cache_dir: str | os.PathLike[str] | None,
    download_if_missing: bool,
) -> Path:
    """Return a verified cached file, downloading a fresh copy if needed."""
    if cache_dir is None:
        cache_home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        base_dir = Path(cache_home).expanduser()
        directory = base_dir / "causalis" / "datasets"
    else:
        directory = Path(cache_dir).expanduser()
    path = directory / filename

    try:
        existing_sha256 = _file_sha256(path)
    except FileNotFoundError:
        if not download_if_missing:
            raise FileNotFoundError(
                f"Dataset file is missing from the cache at {path}. "
                "Enable downloads or pass a local file with path=."
            ) from None
    else:
        if existing_sha256 == sha256:
            return path
        if not download_if_missing:
            raise ValueError(
                f"Dataset file at {path} failed SHA-256 verification. "
                "Enable downloads to refresh the cache or pass a local file with path=."
            )

    directory.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            dir=directory,
            prefix=f".{filename}.",
            delete=False,
        ) as target:
            temp_path = Path(target.name)
            try:
                with urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as source:
                    copyfileobj(source, target, length=_CHUNK_SIZE)
            except (OSError, HTTPException) as error:
                raise OSError(
                    f"Could not download dataset from {url} into {directory}. "
                    "Check the connection and cache directory or pass a local file "
                    "with path=."
                ) from error

        downloaded_sha256 = _file_sha256(temp_path)
        if downloaded_sha256 != sha256:
            raise ValueError(
                f"Dataset download from {url} failed SHA-256 verification "
                f"(expected {sha256}, received {downloaded_sha256})."
            )
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return path
