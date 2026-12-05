"""Compatibility import for one-hot sensitivity diagnostics."""

import sys
from causalis.scenarios.unconfoundedness.refutation.unconfoundedness import _multi_sensitivity

sys.modules[__name__] = _multi_sensitivity
