"""Compatibility imports for multi-arm generators now implemented in causaldata."""

from causalis.data_contracts.multicausaldata import MultiCausalData
from .base import MultiCausalDatasetGenerator
from .coverage import (
    MultiIRMCoverageSample,
    generate_multi_irm_binary,
    generate_multi_irm_count,
    generate_multi_irm_gamma,
    generate_multi_irm_linear,
)
from .cx import generate_multi_dml_cx_26
from .functional import generate_multitreatment
from .observational import (
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
)


__all__ = [
    "MultiCausalData",
    "MultiCausalDatasetGenerator",
    "MultiIRMCoverageSample",
    "generate_multitreatment",
    "generate_multi_irm_binary",
    "generate_multi_irm_count",
    "generate_multi_irm_gamma",
    "generate_multi_irm_linear",
    "generate_multitreatment_gamma_26",
    "generate_multitreatment_binary_26",
    "generate_multitreatment_irm_26",
    "generate_multi_dml_cx_26",
]
