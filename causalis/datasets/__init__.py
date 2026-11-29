"""Load empirical datasets from a local file or a verified download cache.

``fetch_*`` functions return the source tables. ``load_*`` functions return
analysis-ready ``CausalData`` or ``MultiCausalData`` objects with explicit
treatment and outcome roles.
Downloads occur only on request. Pass ``download_if_missing=False`` to use
the cache offline or pass ``path`` to read a local source file directly.
The default cache is ``causalis/datasets`` under ``XDG_CACHE_HOME`` or
``~/.cache``.
"""

from ._401k import fetch_401k, load_401k_eligibility
from ._hillstrom import fetch_hillstrom, load_hillstrom
from ._pennsylvania_bonus import fetch_pennsylvania_bonus, load_pennsylvania_bonus

__all__ = [
    "fetch_401k",
    "fetch_hillstrom",
    "fetch_pennsylvania_bonus",
    "load_401k_eligibility",
    "load_hillstrom",
    "load_pennsylvania_bonus",
]
