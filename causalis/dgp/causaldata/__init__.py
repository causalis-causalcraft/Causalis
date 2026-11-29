"""Tabular DGPs for binary and multi-arm treatments and their oracle effects."""

from causalis.data_contracts.causaldata import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData

from .base import CausalDatasetGenerator
from .classic_rct import classic_rct_gamma_26, generate_classic_rct_26
from .clustered import generate_obs_clustered
from .coverage import (
    IRMCoverageSample,
    generate_irm_binary,
    generate_irm_clustered,
    generate_irm_linear,
    generate_irm_two_part,
)
from .cuped import generate_cuped_tweedie_26, make_cuped_binary_26
from .cx import generate_multi_dml_cx_26
from .functional import (
    generate_rct,
    generate_classic_rct,
    classic_rct_gamma,
    obs_linear_effect,
    make_cuped_tweedie,
    generate_cuped_binary,
    make_gold_linear,
)
from .multi_base import MultiCausalDatasetGenerator
from .multi_coverage import (
    MultiIRMCoverageSample,
    generate_multi_irm_binary,
    generate_multi_irm_count,
    generate_multi_irm_gamma,
    generate_multi_irm_linear,
)
from .multi_functional import generate_multitreatment
from .multi_observational import (
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
)
from .observational import (
    generate_obs_hte_26,
    generate_obs_hte_binary_26,
    obs_linear_26_dataset,
)
from .rich import generate_obs_hte_26_rich

__all__ = [
    "CausalData",
    "CausalDatasetGenerator",
    "IRMCoverageSample",
    "generate_irm_binary",
    "generate_irm_clustered",
    "generate_irm_linear",
    "generate_irm_two_part",
    "generate_obs_clustered",
    "generate_rct",
    "generate_classic_rct",
    "classic_rct_gamma",
    "obs_linear_effect",
    "make_cuped_tweedie",
    "generate_cuped_binary",
    "make_gold_linear",
    "obs_linear_26_dataset",
    "generate_classic_rct_26",
    "classic_rct_gamma_26",
    "generate_cuped_tweedie_26",
    "make_cuped_binary_26",
    "generate_obs_hte_26",
    "generate_obs_hte_26_rich",
    "generate_obs_hte_binary_26",
    "MultiCausalData",
    "MultiCausalDatasetGenerator",
    "MultiIRMCoverageSample",
    "generate_multi_irm_binary",
    "generate_multi_irm_count",
    "generate_multi_irm_gamma",
    "generate_multi_irm_linear",
    "generate_multitreatment",
    "generate_multitreatment_binary_26",
    "generate_multitreatment_gamma_26",
    "generate_multitreatment_irm_26",
    "generate_multi_dml_cx_26",
]
