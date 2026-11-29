import pytest

from causalis import data_contracts, dgp
from causalis.dgp import causaldata, multicausaldata
from causalis.scenarios.multi_unconfoundedness import dgp as multi_irm_dgp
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
    for name in multicausaldata.__all__:
        assert getattr(multicausaldata, name) is getattr(causaldata, name)
    assert multicausaldata.functional.generate_multitreatment is causaldata.generate_multitreatment
    assert multicausaldata.cx.generate_multi_dml_cx_26 is multi_irm_dgp.multi_dml_cx_26


def test_linear_irm_generator_remains_available_from_data_contracts():
    assert data_contracts.obs_linear_26_dataset is dgp.obs_linear_26_dataset
