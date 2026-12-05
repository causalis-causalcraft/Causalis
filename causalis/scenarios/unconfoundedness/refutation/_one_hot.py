"""Identify one-hot diagnostics and verify external rows against the fitted sample."""

from typing import Any

import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.data_contracts.causal_diagnostic_data import (
    MultiUnconfoundednessDiagnosticData, UnconfoundednessDiagnosticData,
)
from causalis.data_contracts.causal_estimate import CausalEstimate
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from ._shared import _index_digest, _numeric_digest


def is_one_hot(value: Any) -> bool:
    """Resolve the fitted treatment encoding without materializing treatment data."""
    if isinstance(value, (MultiCausalEstimate, MultiUnconfoundednessDiagnosticData, MultiCausalData)):
        return True
    if isinstance(value, (CausalEstimate, UnconfoundednessDiagnosticData)):
        return False
    if isinstance(value, CausalData):
        return len(value.treatment_names) > 1
    if isinstance(value, dict):
        for key in ("estimate", "diagnostic_data", "model", "data"):
            item = value.get(key)
            if item is not None and not isinstance(item, str) and is_one_hot(item):
                return True
        probabilities = value.get("m_hat")
        if "contrast_labels" in value and value["contrast_labels"] is not None:
            return True
        coefficients = value.get("coefficient")
        if coefficients is not None and np.size(coefficients) > 1:
            return True
    else:
        # A fitted IRM can be refitted on different data. Prefer its fit-time mode.
        if getattr(value, "_one_hot_model", None) is not None:
            return True
        data = getattr(value, "data", None)
        if isinstance(data, (CausalData, MultiCausalData)):
            return is_one_hot(data)
        diagnostic = getattr(value, "diagnostic_data", None)
        if diagnostic is not None:
            return is_one_hot(diagnostic)
        probabilities = getattr(value, "m_hat", None)
        if probabilities is None:
            probabilities = getattr(value, "m_hat_", None)
    if probabilities is None:
        return False
    shape = np.shape(probabilities)
    return len(shape) == 2 and shape[1] >= 2


def fitted_arm_names(estimate: MultiCausalEstimate) -> list[str]:
    """Get control-first treatment labels after checking the stored column order."""
    names = list(estimate.treatment)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Treatment must identify the control followed by distinct active arms.")
    saved = getattr(estimate.diagnostic_data, "treatment_names", None)
    if saved is not None and names != list(saved):
        raise ValueError("Treatment names and order must match the fitted diagnostics.")
    return names


def validate_one_hot_data(data: CausalData | MultiCausalData, estimate: MultiCausalEstimate) -> None:
    """Reject mismatched role declarations before labelling any saved arrays."""
    if not isinstance(data, (CausalData, MultiCausalData)) or len(data.treatment_names) < 2:
        raise TypeError("data must be one-hot CausalData or MultiCausalData.")
    if not isinstance(estimate, MultiCausalEstimate):
        raise TypeError("estimate must be a MultiCausalEstimate for one-hot treatment.")
    names = data.treatment_names
    if fitted_arm_names(estimate) != list(names) or data.control_treatment != names[0]:
        raise ValueError("estimate.treatment must match the fitted control and treatment names in order.")
    if estimate.outcome != data.outcome_name:
        raise ValueError("estimate.outcome must match data.outcome_name.")
    if list(estimate.confounders) != list(data.confounders):
        raise ValueError("data.confounders must match the fitted confounders in order.")
    saved_x = getattr(estimate.diagnostic_data, "x_names", None)
    if saved_x is not None and list(saved_x) != list(estimate.confounders):
        raise ValueError("Estimate confounders must match the fitted diagnostic columns in order.")
    if getattr(data, "cluster_name", None) is not None:
        raise ValueError("One-hot IRM diagnostics require the original unclustered data.")


def _check_fingerprint(data: CausalData | MultiCausalData, fingerprint: dict) -> None:
    frame = data.df
    message = "Supplied data must match the fitted sample contents and row order."
    if len(frame) != fingerprint["n_obs"] or _index_digest(frame.index) != fingerprint["index_hash"]:
        raise ValueError(message)
    if "user_id_name" in fingerprint:
        user_id = fingerprint["user_id_name"]
        if data.user_id_name != user_id:
            raise ValueError(message)
        if user_id is not None and _index_digest(pd.Index(frame[user_id])) != fingerprint["user_id_hash"]:
            raise ValueError(message)
    # Legacy fit digests store indicators as platform integers. Reject edited
    # fractional values that an integer cast would silently truncate.
    for name in data.treatment_names:
        values = frame[name].to_numpy(copy=False)
        if values.dtype.kind not in "biu" and not np.all((values == 0) | (values == 1)):
            raise ValueError(message)
    for key, columns, dtype in (
        ("y_hash", [data.outcome_name], float),
        ("d_hash", data.treatment_names, int),
        ("x_hash", data.confounders, float),
    ):
        if _numeric_digest(frame, columns, dtype) != fingerprint[key]:
            raise ValueError(message)


def check_model_sample(data: CausalData | MultiCausalData, model: Any) -> None:
    """Verify data used for a short-model refit against the fitted long model."""
    if not isinstance(data, (CausalData, MultiCausalData)) or len(data.treatment_names) < 2:
        raise TypeError("data must be one-hot CausalData or MultiCausalData.")
    backend = getattr(model, "_one_hot_model", None)
    if backend is not None:
        model = backend
    names = tuple(data.treatment_names)
    fitted_data = model.data
    expected_names = getattr(model, "_fit_treatment_names_", fitted_data.treatment_names)
    expected_confounders = getattr(model, "_fit_confounder_names_", fitted_data.confounders)
    expected_outcome = getattr(model, "_fit_outcome_name_", fitted_data.outcome_name)
    if (names != tuple(expected_names) or data.control_treatment != names[0]
            or tuple(data.confounders) != tuple(expected_confounders)
            or data.outcome_name != expected_outcome or getattr(data, "cluster_name", None) is not None):
        raise ValueError("Treatment, control, outcome and confounders must match the fitted model.")
    fingerprint = model._diagnostic_sample_fingerprint()
    if fingerprint is None:
        raise ValueError("Cannot verify fit-time sample alignment. Refit the long model.")
    _check_fingerprint(data, fingerprint)


def check_external_sample(data: CausalData | MultiCausalData, estimate: MultiCausalEstimate) -> None:
    """Check fit-time row identity before combining external and stored arrays."""
    validate_one_hot_data(data, estimate)
    diag = estimate.diagnostic_data
    model = getattr(diag, "_model", None)
    fingerprint = getattr(diag, "sample_fingerprint", None)
    if fingerprint is None:
        fingerprint = getattr(model, "_fit_sample_fingerprint_", None)
    if fingerprint is not None:
        _check_fingerprint(data, fingerprint)
        return

    # Older, manually built diagnostics have no fingerprint. Compare the
    # retained arrays column by column, including snapshots with y shaped (n, 1).
    frame = data.df
    message = "Supplied data must match the fitted sample contents and row order."
    compared = False
    for key, columns in (("x", data.confounders), ("y", [data.outcome_name]), ("d", data.treatment_names)):
        saved = getattr(diag, key, None)
        if saved is None or not len(columns):
            continue
        saved = np.asarray(saved)
        if saved.ndim == 1 and len(columns) == 1:
            saved = saved[:, None]
        if saved.shape != (len(frame), len(columns)):
            raise ValueError(message)
        for j, name in enumerate(columns):
            if not np.array_equal(frame[name].to_numpy(dtype=float), saved[:, j], equal_nan=True):
                raise ValueError(message)
        compared = True
    if not compared:
        raise ValueError("External rows cannot be aligned with these diagnostics. Refit with diagnostics.")
