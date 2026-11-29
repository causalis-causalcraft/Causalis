"""Compatibility imports for the multi-arm IRM coverage designs."""

from ..causaldata.multi_coverage import (
    MultiIRMCoverageSample,
    generate_multi_irm_binary,
    generate_multi_irm_count,
    generate_multi_irm_gamma,
    generate_multi_irm_linear,
)

__all__ = [
    "MultiIRMCoverageSample",
    "generate_multi_irm_linear",
    "generate_multi_irm_binary",
    "generate_multi_irm_count",
    "generate_multi_irm_gamma",
]
