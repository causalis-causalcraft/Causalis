"""Resolve the outcome and treatment groups for descriptive statistics and plots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from causalis.data_contracts import CausalData, MultiCausalData


def resolve_outcome_groups(
    data: CausalData | MultiCausalData,
    treatment: str | None = None,
    outcome: str | None = None,
) -> tuple[pd.DataFrame, str, str, list[str] | None]:
    """Return a frame, grouping column, outcome column, and optional arm order."""
    df = data.df
    if outcome is None:
        outcome_attr = data.outcome
        outcome = outcome_attr.name if isinstance(outcome_attr, pd.Series) else outcome_attr
    if outcome not in df:
        raise ValueError("Specified treatment/outcome columns not found in DataFrame.")

    if treatment is None and getattr(data, "control_treatment", None) is not None:
        arms = data.treatment_names
        if any(arm not in df for arm in arms):
            raise ValueError("Specified treatment/outcome columns not found in DataFrame.")

        # Match row-wise argmax, including first-column tie breaking on a
        # mutated frame, without materializing a rows-by-arms integer matrix.
        value_dtype = np.int8 if all(df[arm].dtype == np.int8 for arm in arms) else int
        best = df[arms[0]].to_numpy(dtype=value_dtype, copy=True)
        codes = np.zeros(len(df), dtype=np.min_scalar_type(-len(arms)))
        for code, arm in enumerate(arms[1:], start=1):
            values = df[arm].to_numpy(dtype=value_dtype, copy=False)
            codes[values > best] = code
            np.maximum(best, values, out=best)
        labels = pd.Categorical.from_codes(codes, categories=arms, ordered=True)

        treatment = "treatment"
        while treatment in df:
            treatment = "_" + treatment
        frame = pd.DataFrame({treatment: labels, outcome: df[outcome]}, index=df.index, copy=False)
        return frame, treatment, outcome, arms

    if treatment is None:
        treatment_attr = data.treatment
        treatment = treatment_attr.name if isinstance(treatment_attr, pd.Series) else treatment_attr
    if treatment not in df:
        raise ValueError("Specified treatment/outcome columns not found in DataFrame.")
    return df, treatment, outcome, None
