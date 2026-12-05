import numpy as np
import pandas as pd

from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness.dgp import generate_multi_dml_cx_26, multi_dml_cx_26


def test_cx_generator_exports():
    from causalis.dgp import generate_multi_dml_cx_26 as public_generator
    from causalis.dgp.multicausaldata import generate_multi_dml_cx_26 as family_generator

    assert public_generator is family_generator is generate_multi_dml_cx_26 is multi_dml_cx_26


def test_multi_dml_cx_26_is_one_hot_and_returns_expected_metadata():
    data = generate_multi_dml_cx_26(
        n=4000,
        seed=314,
        include_oracle=False,
        return_causal_data=True,
    )

    assert data.treatment_names == ["control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg"]
    assert data.control_treatment == "control"
    assert isinstance(data, CausalData)
    assert data.outcome_name == "y"
    pd.testing.assert_series_equal(data.outcome, data.df["y"])

    treatment_frame = data.df[data.treatment_names]
    assert treatment_frame.sum(axis=1).eq(1.0).all()
    assert all(treatment_frame[col].sum() > 0 for col in data.treatment_names)


def test_multi_dml_cx_26_oracle_effects_match_notebook_story():
    df = generate_multi_dml_cx_26(
        n=4000,
        seed=2718,
        include_oracle=True,
        return_causal_data=False,
    )

    required = {
        "g_control",
        "g_neg_contact_flg",
        "g_error_flg",
        "g_neg_contact_flg_error_flg",
        "cate_neg_contact_flg",
        "cate_error_flg",
        "cate_neg_contact_flg_error_flg",
        "tau_link_control",
        "tau_link_neg_contact_flg",
        "tau_link_error_flg",
        "tau_link_neg_contact_flg_error_flg",
    }
    assert required.issubset(df.columns)

    cate_contact = df["cate_neg_contact_flg"].to_numpy(dtype=float)
    cate_repeat = df["cate_error_flg"].to_numpy(dtype=float)
    cate_both = df["cate_neg_contact_flg_error_flg"].to_numpy(dtype=float)

    assert np.allclose(cate_contact, 0.0, atol=1e-12, rtol=0.0)
    assert np.all(cate_repeat < 0.0)
    assert np.all(cate_both < 0.0)
    assert np.allclose(cate_repeat, cate_both, atol=1e-12, rtol=0.0)


def test_cx_default_streams_match_conditional_oracles():
    frame = generate_multi_dml_cx_26(
        n=20_000, seed=17, include_oracle=True, return_causal_data=False,
    )
    channels = frame[["channel_web", "channel_partner", "channel_callcenter"]].to_numpy()
    arms = ["control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg"]
    treatment = frame[arms].to_numpy()
    propensity = frame[[f"m_{arm}" for arm in arms]].to_numpy()
    for channel in np.unique(channels, axis=0):
        in_channel = (channels == channel).all(axis=1)
        residual = (treatment[in_channel] - propensity[in_channel]).sum(axis=0)
        probability = propensity[in_channel]
        expected_sd = np.sqrt((probability * (1 - probability)).sum(axis=0))
        assert np.all(np.abs(residual) < 5 * expected_sd)

    region_indicators = frame[["region_B", "region_C", "region_D"]].to_numpy()
    outcome = frame["y"].to_numpy()
    expectation = (treatment * frame[[f"g_{arm}" for arm in arms]].to_numpy()).sum(axis=1)
    for region in np.unique(region_indicators, axis=0):
        in_region = (region_indicators == region).all(axis=1)
        residual = (outcome[in_region] - expectation[in_region]).sum()
        probability = expectation[in_region]
        expected_sd = np.sqrt((probability * (1 - probability)).sum())
        assert np.abs(residual) < 5 * expected_sd


def test_cx_legacy_mode_uses_original_covariate_and_model_streams():
    n, seed = 256, 7
    frame = generate_multi_dml_cx_26(
        n=n, seed=seed, include_oracle=True, return_causal_data=False, independent_streams=False,
    )
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=n)
    np.testing.assert_array_equal(frame["age"], np.clip(37 + 11 * normal, 18, 70).round())
    arms = ["control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg"]
    m = frame[[f"m_{arm}" for arm in arms]].to_numpy()
    assigned = (rng.random(n)[:, None] >= np.cumsum(m[:, :-1], axis=1)).sum(axis=1)
    np.testing.assert_array_equal(frame[arms].to_numpy().argmax(axis=1), assigned)
