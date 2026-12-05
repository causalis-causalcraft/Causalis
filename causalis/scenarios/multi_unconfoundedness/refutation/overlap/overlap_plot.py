"""Compatibility import for the one-hot diagnostic implementation."""

import sys

from causalis.scenarios.unconfoundedness.refutation.overlap import _multi_overlap_plot

sys.modules[__name__] = _multi_overlap_plot
