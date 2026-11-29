"""Compatibility imports for the multi-treatment observational designs."""

from ..causaldata import (
    MultiCausalData,
    generate_multitreatment,
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
)

__all__ = [
    "MultiCausalData",
    "generate_multitreatment",    "generate_multitreatment_binary_26",
    "generate_multitreatment_gamma_26",
    "generate_multitreatment_irm_26",
]
