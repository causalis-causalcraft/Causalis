"""Compatibility imports for the multi-arm causal data generator."""

from causalis.data_contracts.multicausaldata import MultiCausalData

from ..causaldata.multi_base import MultiCausalDatasetGenerator, _softmax

__all__ = ["MultiCausalData", "MultiCausalDatasetGenerator"]
