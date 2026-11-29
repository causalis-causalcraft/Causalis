import numpy as np


from causalis.dgp import generate_rct, obs_linear_effect


def test_observational_ancillary_noise_is_independent_across_customers():
    data = obs_linear_effect(n=4000, k=1, random_state=17, add_ancillary=True, deterministic_ids=True)
    # Reusing the X stream made age noise, after four random coefficients,
    # equal to the baseline normal of the customer four rows ahead.
    correlation = np.corrcoef(data.age.to_numpy()[:-4], data.x1.to_numpy()[4:])[0, 1]
    assert abs(correlation) < 0.07


def test_rct_ancillary_columns_do_not_depend_on_realized_y_when_seed_fixed():
    """Regression test: ancillary features must not be generated from the realized outcome.

    With fixed random_state, changing only the outcome parameters should change y (and g0/g1)
    but must not change ancillary columns.
    """

    common_kwargs = dict(
        n=2000,
        split=0.5,
        random_state=123,
        outcome_type="normal",
        k=3,
        add_ancillary=True,
        deterministic_ids=True,
    )

    df_a = generate_rct(
        **common_kwargs,
        outcome_params={"mean": {"A": 0.0, "B": 0.2}, "std": 1.0},
    )
    df_b = generate_rct(
        **common_kwargs,
        outcome_params={"mean": {"A": 0.0, "B": 1.2}, "std": 1.0},
    )

    # Sanity: y must change when only outcome parameters change
    assert float(np.mean(np.abs(df_a["y"].to_numpy() - df_b["y"].to_numpy()))) > 1e-3

    ancillary_cols = [
        "y_pre",
        "user_id",
        "age",
        "cnt_trans",
        "platform_Android",
        "platform_iOS",
        "invited_friend",
    ]

    for c in ancillary_cols:
        assert df_a[c].equals(df_b[c]), f"Ancillary column '{c}' should be invariant to outcome params under fixed seed."


def test_rct_ancillary_columns_do_not_depend_on_treatment_split_when_seed_fixed():
    """Ancillary columns should be baseline-only: invariant to treatment-rate (split).

    With fixed random_state, changing split should change treatment assignment,
    but must not change baseline ancillary columns.
    """

    common_kwargs = dict(
        n=2000,
        random_state=321,
        outcome_type="binary",
        k=4,
        add_ancillary=True,
        deterministic_ids=True,
    )

    df_a = generate_rct(**common_kwargs, split=0.3)
    df_b = generate_rct(**common_kwargs, split=0.8)

    # Sanity: treatment should change when split changes
    assert float(np.mean(np.abs(df_a["d"].to_numpy() - df_b["d"].to_numpy()))) > 1e-3

    ancillary_cols = [
        "y_pre",
        "user_id",
        "age",
        "cnt_trans",
        "platform_Android",
        "platform_iOS",
        "invited_friend",
    ]

    for c in ancillary_cols:
        assert df_a[c].equals(df_b[c]), f"Ancillary column '{c}' should be invariant to split under fixed seed."

def test_explicit_outcome_model_is_preserved_when_adding_preperiod():
    options = dict(n=2000, k=2, use_prognostic=False, beta_y=[0.25, 0.0],
                   outcome_type="normal", random_state=9, deterministic_ids=True)
    plain = generate_rct(**options, add_pre=False)
    enriched = generate_rct(**options, add_pre=True)
    for name in plain:
        np.testing.assert_array_equal(plain[name], enriched[name])
    np.testing.assert_allclose(enriched.g0, 0.25 * enriched.x1)
    assert enriched.attrs["preperiod"]["y_pre"]["mode"] == "independent_pilot"
