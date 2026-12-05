"""Compatibility import for the one-hot diagnostic implementation."""

import sys

from causalis.scenarios.unconfoundedness.refutation.unconfoundedness import _multi_unconfoundedness_validation

sys.modules[__name__] = _multi_unconfoundedness_validation
