"""Compatibility import for the one-hot diagnostic implementation."""

import sys

from causalis.scenarios.unconfoundedness.refutation.score import _multi_score_validation

sys.modules[__name__] = _multi_score_validation
