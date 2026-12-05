"""Compatibility alias for :mod:`causalis.scenarios.unconfoundedness._multi_utils`."""

import sys

from causalis.scenarios.unconfoundedness import _multi_utils

sys.modules[__name__] = _multi_utils
