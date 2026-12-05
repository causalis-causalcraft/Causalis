"""Observational DGPs for IRM with binary or one-hot treatment.

Contract-returning generators produce ``CausalData``. For one-hot data the
first treatment name is the control. Pass ``return_causal_data=False`` to
generators with that option to obtain the original simulation frame, including
oracle columns when requested. Coverage samples expose their oracles separately.
"""

from causalis.dgp.causaldata import (
    CausalData,
    CausalDatasetGenerator,
    IRMCoverageSample,
    MultiCausalDatasetGenerator,
    MultiIRMCoverageSample,
    generate_irm_binary,
    generate_irm_clustered,
    generate_irm_linear,
    generate_irm_two_part,
    generate_multi_dml_cx_26,
    generate_multi_irm_binary,
    generate_multi_irm_count,
    generate_multi_irm_gamma,
    generate_multi_irm_linear,
    generate_multitreatment,
    generate_multitreatment_binary_26,
    generate_multitreatment_gamma_26,
    generate_multitreatment_irm_26,
    generate_obs_clustered,
    generate_obs_hte_26,
    generate_obs_hte_26_rich,
    generate_obs_hte_binary_26,
    obs_linear_26_dataset,
    obs_linear_effect,
)

multi_dml_cx_26 = generate_multi_dml_cx_26

__all__ = [
    "CausalData", "CausalDatasetGenerator", "IRMCoverageSample",
    "generate_irm_binary", "generate_irm_clustered", "generate_irm_linear",
    "generate_irm_two_part", "generate_obs_clustered", "generate_obs_hte_26",
    "generate_obs_hte_26_rich", "generate_obs_hte_binary_26", "obs_linear_26_dataset",
    "obs_linear_effect",
    "MultiCausalDatasetGenerator", "MultiIRMCoverageSample",
    "generate_multi_irm_binary", "generate_multi_irm_count", "generate_multi_irm_gamma",
    "generate_multi_irm_linear", "generate_multitreatment", "generate_multitreatment_binary_26",
    "generate_multitreatment_gamma_26", "generate_multitreatment_irm_26",
    "generate_multi_dml_cx_26", "multi_dml_cx_26",
]
