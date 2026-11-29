"""Compatibility imports for the multi-treatment IRM generators."""

from causalis.dgp.causaldata import (
    MultiCausalData,
    generate_multi_dml_cx_26,
    generate_multitreatment,
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
)

multi_dml_cx_26 = generate_multi_dml_cx_26

__all__ = [
    "MultiCausalData",
    "generate_multi_dml_cx_26",
    "generate_multitreatment",
    "generate_multitreatment_binary_26",
    "generate_multitreatment_gamma_26",
    "generate_multitreatment_irm_26",
    "multi_dml_cx_26",
]
