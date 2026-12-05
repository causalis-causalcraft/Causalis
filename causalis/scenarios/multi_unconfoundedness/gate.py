"""Compatibility alias for :mod:`causalis.scenarios.unconfoundedness._multi_gate`."""

import sys

from causalis.scenarios.unconfoundedness import _multi_gate

sys.modules[__name__] = _multi_gate
