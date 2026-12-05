import pickle

import numpy as np
import pandas as pd
import pytest

from causalis.data_contracts import CausalData, IVCausalData


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "y": np.arange(6, dtype=float),
            "x": [4, 6, 2, 8, 3, 5],
            "id": ["i4", "i1", "i5", "i3", "i6", "i2"],
            "cluster": pd.Categorical(["g", "h", "g", "g", "h", "h"]),
            "b": pd.array([False, True, False, False, True, False], dtype="boolean"),
            "ctrl": pd.array([1, 0, 0, 1, 0, 0], dtype="Int16"),
            "a": [0.0, 1e-13, 1.0, 0.0, 0.0, 1.0 - 1e-13],
            "unused": [None] * 6,
        },
        index=pd.Index([5, 5, 3, 2, 2, 1], name="visit"),
    )


@pytest.fixture
def roles():
    return dict(
        outcome="y", treatment_names=["b", "ctrl", "a"], control_treatment="ctrl",
        confounders=["x"], user_id="id", cluster="cluster",
    )


@pytest.mark.parametrize("construct", [CausalData, CausalData.from_df])
def test_one_hot_roles_and_accessors(frame, roles, construct):
    data = construct(df=frame, **roles)
    names = ["ctrl", "b", "a"]
    expected = frame[names].round().astype("int8")

    assert data.treatment_names == names
    assert roles["treatment_names"] == ["b", "ctrl", "a"]
    assert data.control_treatment == "ctrl"
    with pytest.raises(ValueError):
        _ = data.treatment_name
    pd.testing.assert_frame_equal(data.treatment, expected)
    pd.testing.assert_frame_equal(data.treatments, expected)
    pd.testing.assert_frame_equal(data.X, frame[["x"]])
    pd.testing.assert_series_equal(data.outcome, frame["y"])
    pd.testing.assert_series_equal(data.user_id, frame["id"])
    pd.testing.assert_series_equal(data.cluster, frame["cluster"])
    assert "unused" not in data.df
    assert list(data.get_df().columns) == ["y", "x", *names]
    pd.testing.assert_frame_equal(
        data.get_df(include_outcome=False, include_confounders=False), expected,
    )
    pd.testing.assert_frame_equal(
        data.get_df(include_treatment=False, include_cluster=True, include_user_id=True),
        frame[["y", "x", "id", "cluster"]],
    )


def test_one_hot_data_ownership(frame, roles):
    original = frame.copy(deep=True)
    data = CausalData.from_df(frame, **roles)
    pd.testing.assert_frame_equal(frame, original)
    for selected in (data.treatment, data.treatments, data.get_df()):
        selected.iloc[0, selected.columns.get_loc("ctrl")] = 0
    assert data.df["ctrl"].iloc[0] == 1
    frame.iloc[0, frame.columns.get_loc("y")] = -100
    assert data.outcome.iloc[0] == 0
    data.df.iloc[0, data.df.columns.get_loc("x")] = 42
    assert frame["x"].iloc[0] == 4
    data.df.iloc[0, data.df.columns.get_loc("ctrl")] = 0
    assert data.treatments["ctrl"].iloc[0] == 0


@pytest.mark.parametrize("by_alias", [False, True])
@pytest.mark.parametrize("one_hot", [False, True])
def test_model_dump_validate_round_trip(frame, roles, by_alias, one_hot):
    if one_hot:
        data = CausalData(df=frame, **roles)
    else:
        data = CausalData.from_df(frame, "b", "y", "x", "id", cluster="cluster")
    payload = data.model_dump(by_alias=by_alias)
    if one_hot:
        assert payload["treatment_names"] == ["ctrl", "b", "a"]
    else:
        assert payload["treatment" if by_alias else "treatment_name"] == "b"
    restored = CausalData.model_validate(payload)
    assert restored.treatment_names == data.treatment_names
    assert restored.control_treatment == data.control_treatment
    assert restored.outcome_name == "y"
    assert restored.confounders_names == ["x"]
    assert restored.user_id_name == "id"
    assert restored.cluster_name == "cluster"
    pd.testing.assert_frame_equal(restored.df, data.df)
    if one_hot:
        pd.testing.assert_frame_equal(restored.treatment, data.treatment)
    else:
        assert restored.treatment_name == "b"
        assert restored.treatment_names == ["b"]
        assert restored.control_treatment is None
        pd.testing.assert_series_equal(restored.treatment, frame["b"].astype("int8"))
        pd.testing.assert_frame_equal(restored.treatments, restored.treatment.to_frame())


@pytest.mark.parametrize("alias", [False, True])
def test_accepts_previous_binary_dump(frame, alias):
    if alias:
        previous = dict(outcome="y", treatment="b", confounders=["x"], user_id="id", cluster="cluster")
    else:
        previous = dict(outcome_name="y", treatment_name="b", confounders_names=["x"],
                        user_id_name="id", cluster_name="cluster")
    data = CausalData.model_validate({"df": frame, **previous})
    assert data.treatment_name == "b"
    assert data.treatment_names == ["b"]
    pd.testing.assert_series_equal(data.treatment, frame["b"].astype("int8"))


def test_previous_binary_pickle_and_filtered_dump(frame, monkeypatch):
    data = CausalData.from_df(frame, "b", "y")
    state = data.__getstate__()
    state["__dict__"] = dict(data.model_dump())
    state["__pydantic_fields_set__"] = {"df", "outcome_name", "treatment_name"}
    monkeypatch.setattr(CausalData, "__getstate__", lambda self: state)
    restored = pickle.loads(pickle.dumps(data))
    assert restored.treatment_names == ["b"]
    assert restored.control_treatment is None
    pd.testing.assert_series_equal(restored.treatment, data.treatment)
    assert restored.model_dump(include={"treatment_name"}) == {"treatment_name": "b"}
    assert "treatment" not in restored.model_dump(exclude={"treatment_name"}, by_alias=True)


def test_frames_keep_independent_metadata(frame, roles):
    frame.attrs["experiment"] = {"arms": list(roles["treatment_names"])}
    frame.columns.name = "role"
    data = CausalData.from_df(frame, **roles)
    selected = data.treatments
    assert selected.columns.name == data.df.columns.name == "role"
    assert selected.index.name == "visit"
    assert selected.attrs == frame.attrs
    selected.attrs["experiment"]["arms"].clear()
    data.df.index.name = "stored"
    frame.attrs["experiment"]["arms"].clear()
    assert data.df.attrs["experiment"]["arms"] == roles["treatment_names"]
    assert frame.index.name == "visit"


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"treatment": "a", "treatment_names": ["a", "ctrl"], "control_treatment": "ctrl"},
        {"treatment_name": "a", "treatment_names": ["a", "ctrl"], "control_treatment": "ctrl"},
        {"treatment": "b", "control_treatment": "ctrl"},
        {"treatment_names": [], "control_treatment": "ctrl"},
        {"treatment_names": ["ctrl"], "control_treatment": "ctrl"},
        {"treatment_names": ["ctrl", "b"]},
        {"treatment_names": ["ctrl", "b"], "control_treatment": "a"},
        {"treatment_names": ["ctrl", "b", "b"], "control_treatment": "ctrl"},
        {"treatment_names": ["ctrl", "  "], "control_treatment": "ctrl"},
        {"treatment_names": ["ctrl", "c"], "control_treatment": "ctrl"},
    ],
)
def test_invalid_treatment_specification(frame, spec):
    with pytest.raises((ValueError, TypeError)):
        CausalData(df=frame, outcome="y", **spec)


@pytest.mark.parametrize("count", [2, 15, 16])
def test_one_hot_arm_count_boundaries(count):
    names = [f"d{i}" for i in range(count)]
    frame = pd.DataFrame(np.eye(count, dtype=np.int8), columns=names)
    frame["y"] = np.arange(count) + 10
    roles = dict(treatment_names=names, control_treatment=names[-1], outcome="y")
    if count > 15:
        with pytest.raises(ValueError):
            CausalData.from_df(frame, **roles)
    else:
        data = CausalData.from_df(frame, **roles)
        assert data.treatment_names == [names[-1], *names[:-1]]


@pytest.mark.parametrize("replacement", [
    [0, 0, 0, 0, 0, 1],            # row without an assigned arm
    [1, 0, 1, 0, 0, 1],            # row assigned to two arms
    [0, 2, 1, 0, 0, 1],
    [0, 0, 1 - 1e-8, 0, 0, 1],
    [0, 0, 1, 0, 0, np.inf],
    [0, 0, 1, 0, 0, None],
    [0, 0, 1j, 0, 0, 1],
    ["0", "0", "1", "0", "0", "1"],
])
def test_invalid_one_hot_assignments(frame, roles, replacement):
    with pytest.raises(ValueError):
        CausalData(df=frame.assign(a=replacement), **roles)


def test_absent_arm_is_rejected_after_float_normalization(frame, roles):
    # Every row still belongs to exactly one of the first two arms.
    frame["ctrl"] = (~frame["b"]).astype("int8")
    frame["a"] = [0.0, 1e-13, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        CausalData.from_df(frame, **roles)


def test_binary_float_encoding_stays_exact(frame):
    with pytest.raises(ValueError):
        CausalData.from_df(frame, "a", "y")


@pytest.mark.parametrize("overlap", [
    {"outcome": "a"}, {"confounders": ["b"]}, {"user_id": "ctrl"}, {"cluster": "a"},
])
def test_all_arms_disjoint_from_other_roles(frame, roles, overlap):
    with pytest.raises(ValueError):
        CausalData(df=frame, **{**roles, **overlap})


def test_duplicate_values_checked_against_normalized_arms_except_cluster(frame, roles):
    frame["cluster"] = frame["a"].round().astype("int32")
    CausalData.from_df(frame, **roles)
    frame["x"] = frame["cluster"].astype("float32")
    with pytest.raises(ValueError, match="identical values"):
        CausalData.from_df(frame, **roles)


def test_duplicate_candidates_confirmed_beyond_first_chunk():
    rows = 65_539
    position = rows - 2
    y = np.arange(rows, dtype=np.int64) + 2**60
    d = (np.arange(rows) % 2).astype("int8")
    frame = pd.DataFrame({"y": y, "x": y.copy(), "a": d, "ctrl": 1 - d})
    roles = dict(outcome="y", confounders="x", treatment_names=["ctrl", "a"], control_treatment="ctrl")
    # This one-cell difference is invisible both to the sample and to float64 hashes.
    frame.loc[position, "x"] += 1
    CausalData.from_df(frame, **roles)
    frame.loc[position, "x"] = frame.loc[position, "y"]
    with pytest.raises(ValueError, match="identical values"):
        CausalData.from_df(frame, **roles)


def test_iv_contract_rejects_one_hot(frame, roles):
    frame["z"] = [0, 1, 1, 0, 0, 1]
    with pytest.raises(ValueError):
        IVCausalData(df=frame, instruments="z", **roles)
