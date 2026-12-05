import logging
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import GammaRegressor, LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from causalis.data_contracts import CausalData
from causalis.datasets import load_hillstrom
from causalis.dgp.multicausaldata import (
    generate_multi_dml_cx_26,
    generate_multi_irm_binary,
    generate_multi_irm_count,
    generate_multi_irm_gamma,
    generate_multi_irm_linear,
)
from causalis.scenarios.unconfoundedness import IRM


ALPHA = 0.05
SCORES = ("ATE", "ATTE")
CUSTOMER_DESIGNS = {
    "linear": (
        generate_multi_irm_linear,
        LinearRegression(),
        ("standard_service", "digital_guidance", "concierge_support"),
    ),
    "binary": (
        generate_multi_irm_binary,
        LogisticRegression(max_iter=200),
        ("standard_renewal", "renewal_reminder", "loyalty_discount", "annual_plan_offer"),
    ),
    "count": (
        generate_multi_irm_count,
        PoissonRegressor(alpha=0.001, max_iter=200),
        ("standard_support", "self_service_guide", "callback_offer"),
    ),
    "gamma": (
        generate_multi_irm_gamma,
        GammaRegressor(alpha=0.001, max_iter=200),
        ("standard_claim_review", "digital_claim_review", "adjuster_callback", "priority_processing"),
    ),
}
CX_ARMS = ("control", "neg_contact_flg", "error_flg", "neg_contact_flg_error_flg")
N_CONTRASTS = sum(len(arms) - 1 for _, _, arms in CUSTOMER_DESIGNS.values()) + len(CX_ARMS) - 1
logger = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def limit_native_threads():
    with threadpool_limits(limits=1):
        yield


def _assert_coverage(draw, arms, ml_g, ml_m, population_effects, *, n_replications, design):
    contrasts = [f"{arm} vs {arms[0]}" for arm in arms[1:]]
    covered = {score: np.zeros(len(contrasts), dtype=int) for score in SCORES}
    targets = {}
    for score in SCORES:
        assert tuple(population_effects[score].index) == arms[1:]
        targets[score] = population_effects[score].to_numpy()

    for replication in np.random.SeedSequence(2027).spawn(n_replications):
        data_seed, model_seed = (int(seed) for seed in replication.generate_state(2))
        data = draw(seed=data_seed)
        assert isinstance(data, CausalData)
        assert tuple(data.treatment_names) == arms
        assert data.control_treatment == arms[0]
        model = IRM(
            data,
            ml_g=ml_g,
            ml_m=ml_m,
            n_folds=3,
            n_jobs=1,
            overlap_threshold=0.0,
            random_state=model_seed,
            store_diagnostics=False,
        ).fit()

        for score, truth in targets.items():
            estimate = model.estimate(score=score, alpha=ALPHA, diagnostic_data=False)
            assert estimate.contrast_labels == contrasts
            lower = estimate.ci_lower_absolute
            upper = estimate.ci_upper_absolute
            assert lower.shape == upper.shape == truth.shape
            assert np.isfinite([lower, upper]).all() and (lower < upper).all(), (
                f"{score}: invalid intervals for seed {data_seed}"
            )
            covered[score] += (lower <= truth) & (truth <= upper)

    # Bonferroni controls the chance of a false failure across every contrast and
    # score, while each estimate still reports its usual pointwise 95% intervals.
    min_covered, max_covered = binom.interval(
        1 - 0.05 / (N_CONTRASTS * len(SCORES)), n_replications, 1 - ALPHA
    )
    for score, hits in covered.items():
        for contrast, count in zip(contrasts, hits):
            logger.info("%s %s %s coverage %s/%s", design, score, contrast, count, n_replications)
            assert min_covered <= count <= max_covered, (
                f"{score} {contrast}: 95% intervals covered {count}/{n_replications} "
                f"population effects (expected {int(min_covered)} to {int(max_covered)})"
            )


def _transform_customer_features(x, usage_columns, income_column):
    result = x.copy()
    result[:, usage_columns] = np.log1p(x[:, usage_columns])
    result[:, income_column] = np.log(x[:, income_column])
    return result


@pytest.mark.parametrize(
    ("generate", "outcome_learner", "arms"), CUSTOMER_DESIGNS.values(), ids=CUSTOMER_DESIGNS
)
def test_multi_irm_population_effect_confidence_interval_coverage(generate, outcome_learner, arms):
    template = generate(seed=42)
    observed = template.data.get_df()
    assert template.oracle.index.equals(observed.index)
    assert set(template.oracle.columns).isdisjoint(observed.columns)
    assert np.isfinite(template.oracle.to_numpy()).all()
    assert observed[list(arms)].sum(axis=1).eq(1).all()
    arm_share = observed[list(arms)].mean()
    assert arm_share.min() > 0.05 and arm_share.max() - arm_share.min() > 0.10

    propensity = template.oracle[[f"m_{arm}" for arm in arms]].to_numpy()
    baseline = template.oracle[f"g_{arms[0]}"].to_numpy()
    assert (propensity > 0.01).all()
    np.testing.assert_allclose(propensity.sum(axis=1), 1.0)
    for arm in arms[1:]:
        np.testing.assert_allclose(
            template.oracle[f"cate_{arm}"], template.oracle[f"g_{arm}"] - baseline
        )
    baseline_by_arm = (baseline @ propensity) / propensity.sum(axis=0)
    assert np.max(np.abs(baseline_by_arm[1:] - baseline_by_arm[0])) > 0.1 * baseline.std()

    population_effects = {"ATE": template.ate, "ATTE": template.atte}

    def draw(seed):
        sample = generate(n=4_000, seed=seed)
        pd.testing.assert_series_equal(sample.ate, population_effects["ATE"], check_exact=True)
        pd.testing.assert_series_equal(sample.atte, population_effects["ATTE"], check_exact=True)
        return sample.data

    covariates = list(template.data.confounders)
    transform = FunctionTransformer(
        _transform_customer_features,
        kw_args={
            "usage_columns": [
                covariates.index(name)
                for name in ("tenure_months", "sessions_last_month", "spend_last_month")
            ],
            "income_column": covariates.index("annual_income"),
        },
    )
    _assert_coverage(
        draw,
        arms,
        make_pipeline(transform, StandardScaler(), outcome_learner),
        make_pipeline(transform, StandardScaler(), LogisticRegression(max_iter=200)),
        population_effects,
        n_replications=200,
        design=generate.__name__,
    )


def _cx_population_effects():
    # Independent reference draws integrate the natural-scale CATEs over the
    # population and use arm probabilities to integrate over assignment for ATTE.
    n_batches = 8
    batch_size = 62_500
    active = list(CX_ARMS[1:])
    cate_sum = np.zeros(len(active))
    weighted_cate_sum = np.zeros(len(active))
    propensity_sum = np.zeros(len(active))
    for seed in range(92_000, 92_000 + n_batches):
        reference = generate_multi_dml_cx_26(
            n=batch_size,
            seed=seed,
            include_oracle=True,
            return_causal_data=False,
        )
        cate = reference[[f"cate_{arm}" for arm in active]].to_numpy()
        propensity = reference[[f"m_{arm}" for arm in active]].to_numpy()
        cate_sum += cate.sum(axis=0)
        weighted_cate_sum += (propensity * cate).sum(axis=0)
        propensity_sum += propensity.sum(axis=0)
    return {
        "ATE": pd.Series(cate_sum / (n_batches * batch_size), index=active),
        "ATTE": pd.Series(weighted_cate_sum / propensity_sum, index=active),
    }


def test_multi_irm_cx_population_effect_confidence_interval_coverage():
    population_effects = _cx_population_effects()
    for truth in population_effects.values():
        assert truth["neg_contact_flg"] == pytest.approx(0.0)
        assert (truth[["error_flg", "neg_contact_flg_error_flg"]] < 0.0).all()

    draw = partial(generate_multi_dml_cx_26, n=8_000)
    _assert_coverage(
        draw,
        CX_ARMS,
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        population_effects,
        n_replications=200,
        design=generate_multi_dml_cx_26.__name__,
    )


def test_multi_irm_hillstrom_ate_agrees_with_published_benchmark():
    """Compare both cross-fitted ATEs with the randomized visit-rate uplifts."""
    data = load_hillstrom()
    # Tables 1 and 2 of Radcliffe (2008), https://stochasticsolutions.com/pdf/HillstromChallenge.pdf.
    arm_counts = {"no_email": 21_306, "mens_email": 21_307, "womens_email": 21_387}
    published_ate = {"mens_email": 0.0766, "womens_email": 0.0452}
    contrasts = [f"{arm} vs no_email" for arm in published_ate]
    assert data.control_treatment == "no_email"
    assert data.treatment_names == list(arm_counts)
    assert data.treatments.sum().to_dict() == arm_counts

    estimates = []
    for seed in range(42, 47):
        model = IRM(
            data,
            ml_g=HistGradientBoostingClassifier(
                max_iter=60,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=seed,
            ),
            ml_m=DummyClassifier(strategy="prior"),
            n_folds=5,
            n_jobs=1,
            random_state=seed,
            store_diagnostics=False,
        ).fit()
        result = model.estimate(score="ATE", alpha=ALPHA, diagnostic_data=False)
        assert result.contrast_labels == contrasts
        lower, upper = result.ci_lower_absolute, result.ci_upper_absolute
        assert np.isfinite([result.value, lower, upper]).all()
        assert ((lower < result.value) & (result.value < upper)).all()
        estimates.append(result.value)
        for contrast, value, lo, hi in zip(contrasts, result.value, lower, upper):
            logger.info("Hillstrom %s seed=%d ATE=%.8g, 95%% CI=[%.8g, %.8g]", contrast, seed, value, lo, hi)

    failures = []
    for contrast, median, reference in zip(contrasts, np.median(estimates, axis=0), published_ate.values()):
        relative_error = abs(median - reference) / abs(reference)
        passed = relative_error <= 0.10
        logger.info(
            "Hillstrom %s empirical ATE median=%.8g, published ATE=%.8g, relative error=%.4f%%, %s",
            contrast, median, reference, 100 * relative_error, "PASS" if passed else "FAIL",
        )
        if not passed:
            failures.append(f"{contrast}: median ATE {median:.8g} differs from {reference:.8g} by {relative_error:.2%}")
    assert not failures, "Hillstrom ATE exceeded 10% relative difference for " + ", ".join(failures)
