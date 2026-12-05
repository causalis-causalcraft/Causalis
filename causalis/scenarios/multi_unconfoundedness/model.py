"""Compatibility import for the one-hot IRM implementation."""

import sys

from causalis.scenarios.unconfoundedness import _multi_irm

# Keep legacy imports, pickles, and module-level configuration on one module.
sys.modules[__name__] = _multi_irm
