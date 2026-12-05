from causalis.data_contracts import CausalData


def require_binary_treatment(data: CausalData) -> None:
    """Reject one-hot inputs before retrieving their treatment matrix."""
    if isinstance(data, CausalData) and len(data.treatment_names) != 1:
        raise ValueError("Classic RCT inference requires a single binary treatment column.")
