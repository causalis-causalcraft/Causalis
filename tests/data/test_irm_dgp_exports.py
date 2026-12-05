from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from causalis import data_contracts, dgp
from causalis.dgp import causaldata, multicausaldata
from causalis.scenarios.multi_unconfoundedness import dgp as multi_irm_dgp
from causalis.scenarios.unconfoundedness import IRM
from causalis.scenarios.unconfoundedness import dgp as irm_dgp


@pytest.mark.parametrize(
    ("name", "family", "scenario"),
    [
        ("obs_linear_26_dataset", causaldata, irm_dgp),
        ("generate_obs_hte_26", causaldata, irm_dgp),
        ("generate_obs_hte_binary_26", causaldata, irm_dgp),
        ("generate_multitreatment_binary_26", multicausaldata, multi_irm_dgp),
        ("generate_multitreatment_gamma_26", multicausaldata, multi_irm_dgp),
        ("generate_multitreatment_irm_26", multicausaldata, multi_irm_dgp),
    ],
)
def test_irm_generators_are_exported_through_existing_and_public_paths(name, family, scenario):
    canonical = getattr(causaldata, name)
    assert getattr(dgp, name) is getattr(family, name) is getattr(scenario, name) is canonical


def test_multi_package_and_legacy_submodules_forward_to_causaldata():
    assert multi_irm_dgp.MultiCausalData is multicausaldata.MultiCausalData is data_contracts.MultiCausalData
    for name in multicausaldata.__all__:
        assert getattr(multicausaldata, name) is getattr(causaldata, name)
        if name != "MultiCausalData":
            assert getattr(irm_dgp, name) is getattr(causaldata, name)
    for name in multi_irm_dgp.__all__:
        if name != "MultiCausalData":
            assert getattr(multi_irm_dgp, name) is getattr(irm_dgp, name)
    assert multicausaldata.functional.generate_multitreatment is causaldata.generate_multitreatment
    assert irm_dgp.multi_dml_cx_26 is causaldata.cx.generate_multi_dml_cx_26


@pytest.mark.parametrize("old_leaf,new_leaf,names", [
    ("base", "multi_base", ["MultiCausalDatasetGenerator"]),
    ("functional", "multi_functional", ["generate_multitreatment"]),
    ("observational", "multi_observational", [
        "generate_multitreatment_binary_26", "generate_multitreatment_gamma_26", "generate_multitreatment_irm_26",
    ]),
    ("cx", "cx", ["generate_multi_dml_cx_26"]),
    ("coverage", "multi_coverage", [
        "MultiIRMCoverageSample", "generate_multi_irm_linear", "generate_multi_irm_binary",
        "generate_multi_irm_count", "generate_multi_irm_gamma",
    ]),
])
def test_legacy_leaf_exports_are_the_same_objects(old_leaf, new_leaf, names):
    old_module = import_module(f"causalis.dgp.multicausaldata.{old_leaf}")
    new_module = import_module(f"causalis.dgp.causaldata.{new_leaf}")
    for name in names:
        assert getattr(old_module, name) is getattr(new_module, name) is getattr(irm_dgp, name)


def test_linear_irm_generator_remains_available_from_data_contracts():
    assert data_contracts.obs_linear_26_dataset is dgp.obs_linear_26_dataset


@pytest.mark.parametrize("generator", [
    "generate_multitreatment_binary_26", "generate_multitreatment_gamma_26",
    "generate_multitreatment_irm_26", "generate_multi_dml_cx_26",
])
def test_same_seed_reproduces_observed_columns_and_oracles_across_paths(generator):
    old = getattr(multi_irm_dgp, generator)
    new = getattr(irm_dgp, generator)
    options = dict(n=400, seed=7)
    raw = old(**options, include_oracle=True, return_causal_data=False)
    observed = new(**options, include_oracle=False, return_causal_data=False)
    pd.testing.assert_frame_equal(raw[observed.columns], observed, check_exact=True)
    data = new(**options, include_oracle=True, return_causal_data=True)
    assert isinstance(data, data_contracts.CausalData)
    names = data.treatment_names
    assert names[0] == data.control_treatment
    assert all(dtype == np.int8 for dtype in data.treatments.dtypes)
    assert data.treatments.sum(axis=1).eq(1).all()
    assert set(raw) - set(observed)
    assert set(data.df).isdisjoint(set(raw) - set(observed))
    for name in names[1:]:
        np.testing.assert_allclose(raw[f"cate_{name}"], raw[f"g_{name}"] - raw[f"g_{names[0]}"])
    pd.testing.assert_frame_equal(data.df, observed[data.df.columns], check_exact=True, check_dtype=False)


@pytest.mark.parametrize("method", ["to_causal_data", "to_multicausal_data"])
def test_generator_contract_methods_keep_custom_names_and_confounder_projection(method):
    names = ["standard", "offer", "reminder"]
    options = dict(n_treatments=3, d_names=names, k=2, beta_d=[[0., 0.], [1., 0.], [0., 1.]],
                   seed=2026, include_oracle=True)
    raw = causaldata.MultiCausalDatasetGenerator(**options).generate(300)
    generator = multicausaldata.MultiCausalDatasetGenerator(**options)
    data = getattr(generator, method)(300, confounders=["x2", "m_offer"])
    assert isinstance(data, data_contracts.CausalData)
    assert data.treatment_names == names and data.control_treatment == "standard"
    assert data.confounders == ["x2", "m_offer"]
    assert "x1" not in data.df
    pd.testing.assert_frame_equal(data.df, raw[data.df.columns], check_dtype=False, check_exact=True)


@pytest.mark.parametrize("multi", [False, True])
def test_generated_contract_fits_unified_irm_without_conversion(multi):
    if multi:
        names = ["holdout", "sms", "email"]
        data = irm_dgp.generate_multitreatment(
            n=300, k=2, n_treatments=3, random_state=17, d_names=names,
            theta=[0., 0.25, 0.75], return_causal_data=True,
        )
    else:
        data = irm_dgp.obs_linear_26_dataset(n=300, seed=17, return_causal_data=True)
    assert isinstance(data, data_contracts.CausalData)
    model = IRM(data, ml_g=LinearRegression(), ml_m=LogisticRegression(max_iter=300),
                n_folds=3, random_state=42, store_diagnostics=False).fit()
    for score in ("ATE", "ATTE"):
        estimate = model.estimate(score=score)
        if multi:
            assert data.control_treatment == "holdout"
            assert estimate.contrast_labels == ["sms vs holdout", "email vs holdout"]
            assert estimate.value.shape == (2,)
        else:
            assert data.treatment_name == estimate.treatment == "d"
            assert isinstance(data.treatment, pd.Series) and np.ndim(estimate.value) == 0
        assert np.isfinite(estimate.value).all()
