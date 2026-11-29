"""Compatibility imports for the classic randomized-experiment generators."""

from causalis.dgp.causaldata import (
    CausalData,
    classic_rct_gamma,
    classic_rct_gamma_26,
    generate_classic_rct,
    generate_classic_rct_26,
)

__all__ = [
    "CausalData",
    "classic_rct_gamma",
    "classic_rct_gamma_26",
    "generate_classic_rct",
    "generate_classic_rct_26",
]
