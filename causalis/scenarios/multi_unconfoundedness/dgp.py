"""Compatibility imports for one-hot generators in unconfoundedness.dgp."""

from causalis.data_contracts.multicausaldata import MultiCausalData
from causalis.scenarios.unconfoundedness.dgp import (
    generate_multi_dml_cx_26,
    generate_multitreatment,
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
    multi_dml_cx_26,
)

__all__ = [
    "MultiCausalData",
    "generate_multi_dml_cx_26",
    "generate_multitreatment",
    "generate_multitreatment_binary_26",
    "generate_multitreatment_gamma_26",
    "generate_multitreatment_irm_26",
    "multi_dml_cx_26",
]
