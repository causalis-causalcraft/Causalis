"""Compatibility imports for the CUPED dataset generators."""

from causalis.dgp.causaldata import (
    CausalData,
    generate_cuped_binary,
    generate_cuped_tweedie_26,
    make_cuped_binary_26,
    make_cuped_tweedie,
)
from causalis.dgp.causaldata.cuped import _resolve_second_pre_target
from causalis.dgp.causaldata.preperiod import PreCorrSpec, add_preperiod_covariate, corr_on_scale

__all__ = [
    "CausalData",
    "PreCorrSpec",
    "add_preperiod_covariate",
    "corr_on_scale",
    "generate_cuped_binary",
    "generate_cuped_tweedie_26",
    "make_cuped_binary_26",
    "make_cuped_tweedie",
]
