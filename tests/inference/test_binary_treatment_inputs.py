import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from causalis.data_contracts import CausalData
from causalis.scenarios.classic_rct import check_srm
from causalis.scenarios.classic_rct.inference import (
    conversion_ztest,
    ttest,
    welch_permutation_t_test,
)
from causalis.scenarios.classic_rct.model import DiffInMeans
from causalis.scenarios.cuped.model import CUPEDModel
from causalis.shared.rct_design.enrichment import PrognosticEnrichment


@pytest.mark.parametrize(
    "estimator",
    [
        CUPEDModel().fit,
        DiffInMeans().fit,
        ttest,
        conversion_ztest,
        welch_permutation_t_test,
        lambda data: check_srm(data, {"control": 0.5, "active": 0.5}),
        lambda data: PrognosticEnrichment(LogisticRegression()).fit(data, features=["x"]),
    ],
    ids=["cuped", "diff_in_means", "ttest", "conversion", "permutation", "srm", "enrichment"],
)
def test_binary_estimators_reject_one_hot_without_copying_treatments(estimator, monkeypatch):
    df = pd.DataFrame(
        {
            "control": [1, 0, 1, 0],
            "active": [0, 1, 0, 1],
            "outcome": [1, 1, 0, 0],
            "x": [2.4, 3.9, 0.6, 1.8],
            "id": ["u1", "u2", "u3", "u4"],
        }
    )
    data = CausalData.from_df(
        df, treatment_names=["active", "control"], control_treatment="control",
        outcome="outcome", confounders="x", user_id="id",
    )

    def unexpected_matrix_access(self):
        pytest.fail("A binary estimator requested the full treatment matrix.")

    monkeypatch.setattr(CausalData, "treatment", property(unexpected_matrix_access))
    with pytest.raises(ValueError, match="(?i)treatment"):
        estimator(data)
