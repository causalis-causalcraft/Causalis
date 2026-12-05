import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness.refutation import run_unconfoundedness_diagnostics


@pytest.fixture
def detached_balance_estimate():
    rng = np.random.default_rng(16)
    n = 120
    labels = rng.permutation(np.arange(n) % 3)
    names = ["control", "a", "b"]
    df = pd.DataFrame({
        **{name: labels == i for i, name in enumerate(names)},
        "id": rng.permutation(n), "y": rng.normal(size=n), "x": rng.normal(size=n),
    }, index=pd.Index(np.arange(n) // 2, name="batch"))
    roles = dict(outcome="y", treatment_names=names, control_treatment="control",
                 confounders=["x"], user_id="id")
    data = CausalData.from_df(df, **roles)
    estimate = IRM(data, ml_g=DummyRegressor(), ml_m=DummyClassifier(),
                   n_folds=3, random_state=4).fit().estimate()
    # A standalone diagnostic must be able to recover X without the live model.
    diag = estimate.diagnostic_data
    detached = type(diag).model_validate({**diag.model_dump(), "x": None})
    return df, roles, estimate.model_copy(update={"diagnostic_data": detached})


@pytest.mark.parametrize("changed", ["id", "order", "x", "d", "y"])
def test_external_balance_rejects_misaligned_rows(detached_balance_estimate, changed):
    df, roles, estimate = detached_balance_estimate
    data = CausalData.from_df(df, **roles)
    assert len(run_unconfoundedness_diagnostics(data, estimate)["balance"]["smd"].columns) == 2
    if changed == "order":
        df = df.iloc[::-1].copy()
        df.index = data.df.index
    elif changed == "d":
        df[roles["treatment_names"]] = np.roll(df[roles["treatment_names"]].to_numpy(), 1, axis=0)
    else:
        df[changed] = df[changed].to_numpy()[::-1]
    with pytest.raises(ValueError, match="fitted sample"):
        run_unconfoundedness_diagnostics(CausalData.from_df(df, **roles), estimate)
