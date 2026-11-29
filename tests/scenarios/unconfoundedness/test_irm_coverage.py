import logging
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from scipy.stats import binom
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from causalis.data_contracts import CausalData
from causalis.datasets import load_401k_eligibility, load_pennsylvania_bonus
from causalis.dgp.causaldata import (
    generate_irm_binary,
    generate_irm_clustered,
    generate_irm_linear,
    generate_irm_two_part,
    generate_obs_hte_26_rich,
)
from causalis.scenarios.unconfoundedness import IRM


ALPHA = 0.05
RICH_TREATMENT_INTERCEPT = -2.0
CUSTOMER_DESIGNS = (
    pytest.param(generate_irm_linear, LinearRegression(), id="linear"),
    pytest.param(generate_irm_binary, LogisticRegression(max_iter=200), id="binary"),
    pytest.param(generate_irm_two_part, LinearRegression(), id="two-part"),
    pytest.param(generate_irm_clustered, LinearRegression(), id="clustered"),
)
logger = logging.getLogger(__name__)


@pytest.mark.parametrize("clustered", [False, True], ids=["iid", "clustered"])
def test_irm_nuisance_predictions_exclude_training_units(clustered):
    row_ids = np.arange(48)
    clusters = row_ids // 4
    treatment = row_ids % 2
    # Every cluster contains both outcomes in each treatment arm.
    frame = pd.DataFrame(
        {"row_id": row_ids, "cluster": clusters, "d": treatment, "y": (row_ids // 2) % 2}
    )
    data = CausalData.from_df(
        frame, treatment="d", outcome="y", confounders=["row_id"],
        cluster="cluster" if clustered else None,
    )
    units = clusters if clustered else row_ids
    # A distinct probability per learner and row traces each stored prediction.
    expected = {
        "g0": np.linspace(0.1, 0.3, len(row_ids)),
        "g1": np.linspace(0.4, 0.6, len(row_ids)),
        "m": np.linspace(0.7, 0.9, len(row_ids)),
    }

    class HoldoutCheckingClassifier(ClassifierMixin, BaseEstimator):
        def __init__(self, role):
            self.role = role

        def fit(self, X, y):
            rows = X[:, 0].astype(int)
            self.training_units_ = set(units[rows])
            self.role_ = self.role
            if self.role == "g":
                (arm,) = np.unique(treatment[rows])
                self.role_ = f"g{arm}"
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            rows = X[:, 0].astype(int)
            overlap = self.training_units_.intersection(units[rows])
            assert not overlap, f"{self.role_} predicted on training units {sorted(overlap)}"
            probability = expected[self.role_][rows]
            return np.column_stack((1 - probability, probability))

    model = IRM(
        data, ml_g=HoldoutCheckingClassifier("g"), ml_m=HoldoutCheckingClassifier("m"),
        n_folds=3, n_jobs=1, random_state=42,
    ).fit()
    np.testing.assert_array_equal(model.g0_hat_, expected["g0"])
    np.testing.assert_array_equal(model.g1_hat_, expected["g1"])
    np.testing.assert_array_equal(model.m_hat_, expected["m"])


def _assert_population_coverage(
    draw, ml_g, ml_m, population_effects, *, design, n_replications, covariance_type
):
    covered = dict.fromkeys(population_effects, 0)

    for replication in np.random.SeedSequence(2026).spawn(n_replications):
        data_seed, model_seed = (int(seed) for seed in replication.generate_state(2))
        model = IRM(
            draw(seed=data_seed),
            ml_g=ml_g,
            ml_m=ml_m,
            n_folds=3,
            n_jobs=1,
            random_state=model_seed,
            store_diagnostics=False,
        ).fit()

        for score, truth in population_effects.items():
            estimate = model.estimate(score=score, alpha=ALPHA)
            assert estimate.model_options["cov_type"] == covariance_type
            lower = estimate.ci_lower_absolute
            upper = estimate.ci_upper_absolute
            assert np.isfinite([lower, upper]).all() and lower < upper, (
                f"{score}: invalid interval ({lower}, {upper}) for seed {data_seed}"
            )
            covered[score] += lower <= truth <= upper

    # Allow exact binomial Monte Carlo variation, with a 5% familywise
    # false-failure bound across all designs and scores at nominal coverage.
    test_count = (len(CUSTOMER_DESIGNS) + 1) * len(population_effects)
    min_covered, max_covered = binom.interval(
        1 - 0.05 / test_count, n_replications, 1 - ALPHA
    )
    for score, hits in covered.items():
        logger.info("%s %s coverage %s/%s", design, score, hits, n_replications)
        assert min_covered <= hits <= max_covered, (
            f"{score}: 95% intervals covered {hits}/{n_replications} population effects "
            f"(expected {int(min_covered)} to {int(max_covered)})"
        )


def _log_customer_covariates(x, usage_columns, income_column):
    transformed = x.copy()
    transformed[:, usage_columns] = np.log1p(x[:, usage_columns])
    transformed[:, income_column] = np.log(x[:, income_column])
    return transformed


@pytest.mark.parametrize(("generate", "outcome_learner"), CUSTOMER_DESIGNS)
def test_irm_population_effect_confidence_interval_coverage(generate, outcome_learner):
    template = generate(seed=42)
    observed = template.data.get_df()
    assert template.oracle.index.equals(observed.index)
    assert set(template.oracle.columns) == {"m", "g0", "g1", "cate"}
    assert set(template.oracle.columns).isdisjoint(observed.columns)
    assert np.isfinite(template.oracle.to_numpy()).all()
    assert template.oracle["m"].between(0.01, 0.99, inclusive="neither").all()
    np.testing.assert_allclose(
        template.oracle["cate"], template.oracle["g1"] - template.oracle["g0"]
    )

    same_profile = observed["member"].eq(1) & observed["mobile_user"].eq(1)
    assert (template.oracle.loc[same_profile, ["m", "g0"]].nunique() > 100).all()
    assert observed["sessions_last_month"].corr(
        observed["spend_last_month"], method="spearman"
    ) > 0.1

    propensity = template.oracle["m"]
    baseline = template.oracle["g0"]
    baseline_imbalance = np.average(baseline, weights=propensity) - np.average(
        baseline, weights=1 - propensity
    )
    assert abs(baseline_imbalance) > 0.1 * baseline.std()

    population_effects = {"ATE": template.ate, "ATTE": template.atte}

    def draw(seed):
        sample = generate(n=4_000, seed=seed)
        assert sample.ate == population_effects["ATE"]
        assert sample.atte == population_effects["ATTE"]
        return sample.data

    features = list(template.data.confounders)
    # Log-transform skewed covariates, then learn slopes in each training fold.
    transform = FunctionTransformer(
        _log_customer_covariates,
        kw_args={
            "usage_columns": [
                features.index(column)
                for column in ("tenure_months", "sessions_last_month", "spend_last_month")
            ],
            "income_column": features.index("annual_income"),
        },
    )
    ml_g = make_pipeline(transform, StandardScaler(), outcome_learner)
    ml_m = make_pipeline(transform, StandardScaler(), LogisticRegression(max_iter=200))

    with threadpool_limits(limits=1):
        _assert_population_coverage(
            draw,
            ml_g,
            ml_m,
            population_effects,
            design=generate.__name__,
            n_replications=200,
            covariance_type="cluster" if generate is generate_irm_clustered else "iid",
        )


def test_customer_covariates_include_nonbuyers_and_session_counts():
    observed = generate_irm_linear(n=3_000, seed=42).data.get_df()
    spending = observed["spend_last_month"]
    assert spending.eq(0).any() and spending.gt(0).any()
    sessions = observed["sessions_last_month"].to_numpy()
    assert (sessions >= 0).all()
    np.testing.assert_array_equal(sessions, np.floor(sessions))


def test_clustered_customer_design_induces_oracle_score_dependence():
    sample = generate_irm_clustered(n=4_000, seed=42)
    observed = sample.data.get_df(include_cluster=True)
    clusters = observed[sample.data.cluster_name]
    assert clusters.value_counts().nunique() > 1
    y, d = observed["y"], observed["d"]
    g0, g1, m = (sample.oracle[name] for name in ("g0", "g1", "m"))
    # Use the residual part of the oracle ATE score to measure shared shocks.
    score = d * (y - g1) / m - (1 - d) * (y - g0) / (1 - m)
    centered = score - score.mean()
    cluster_scores = centered.groupby(clusters).sum()
    assert np.square(cluster_scores).sum() > 1.5 * np.square(centered).sum()


def _rich_population_effects():
    # Integrate the oracle over a separate population reference draw in batches.
    # Weighting by the oracle propensity integrates out realized treatment.
    n_batches = 8
    batch_size = 125_000
    cate_sum = weighted_cate_sum = propensity_sum = 0.0
    for seed in range(91_000, 91_000 + n_batches):
        reference = generate_obs_hte_26_rich(
            n=batch_size,
            seed=seed,
            include_oracle=True,
            return_causal_data=False,
            treatment_intercept=RICH_TREATMENT_INTERCEPT,
        )
        cate = reference["cate"].to_numpy()
        propensity = reference["m"].to_numpy()
        cate_sum += cate.sum()
        weighted_cate_sum += (propensity * cate).sum()
        propensity_sum += propensity.sum()
    return {
        "ATE": cate_sum / (n_batches * batch_size),
        "ATTE": weighted_cate_sum / propensity_sum,
    }


def test_irm_rich_population_effect_confidence_interval_coverage():
    # The treated arm is about 5% and spending has a long right tail, so use
    # a larger sample to estimate the conditional means and standard errors.
    draw = partial(
        generate_obs_hte_26_rich,
        n=40_000,
        include_oracle=False,
        treatment_intercept=RICH_TREATMENT_INTERCEPT,
    )
    ml_g = make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        PoissonRegressor(alpha=0.1, max_iter=200),
    )
    ml_m = make_pipeline(
        FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=200)
    )

    with threadpool_limits(limits=1):
        population_effects = _rich_population_effects()
        assert abs(population_effects["ATE"] - population_effects["ATTE"]) > 1
        _assert_population_coverage(
            draw,
            ml_g,
            ml_m,
            population_effects,
            design=generate_obs_hte_26_rich.__name__,
            n_replications=150,
            covariance_type="iid",
        )


def test_rich_fixed_treatment_intercept_preserves_covariates_and_outcome_means():
    options = dict(n=500, seed=17, include_oracle=True, return_causal_data=False)
    low = generate_obs_hte_26_rich(**options, treatment_intercept=-2.0)
    high = generate_obs_hte_26_rich(**options, treatment_intercept=-1.0)
    unaffected_columns = low.columns.difference(["d", "m", "m_obs", "y"])
    assert low[unaffected_columns].equals(high[unaffected_columns])
    np.testing.assert_allclose(logit(high["m"]) - logit(low["m"]), 1.0, atol=1e-12)

    calibrated = generate_obs_hte_26_rich(**options)
    assert calibrated["m"].mean() == pytest.approx(0.05, abs=1e-6)


class _ConstantPropensity(ClassifierMixin, BaseEstimator):
    """Return the same assignment probability for every observation."""

    def __init__(self, probability):
        self.probability = probability

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.broadcast_to([1.0 - self.probability, self.probability], (len(X), 2))


# Five-fold DML2 interactive regression, Boosting column, Sections 6.1–6.2.
# Chernozhukov et al. (2018), https://doi.org/10.1111/ectj.12097.
@pytest.mark.parametrize(
    ("name", "load_data", "n_obs", "n_treated", "published_ate", "randomized"),
    [
        ("401k", load_401k_eligibility, 9_915, 3_682, 7_713.0, False),
        (
            "pennsylvania-bonus", partial(load_pennsylvania_bonus, variant="0_vs_4"),
            5_099, 1_745, -0.077, True,
        ),
    ],
    ids=["401k", "pennsylvania-bonus"],
)
def test_irm_empirical_ate_agrees_with_published_benchmark(
    name, load_data, n_obs, n_treated, published_ate, randomized,
):
    """Check agreement with the published ATE on each fixed sample."""
    data = load_data()
    assert len(data.df) == n_obs
    assert int(data.df[data.treatment_name].sum()) == n_treated
    treatment_rate = n_treated / n_obs
    logger.info(
        "%s empirical sample n=%d, treated=%d, control=%d, treatment rate=%.8f",
        name, n_obs, n_treated, n_obs - n_treated, treatment_rate,
    )

    estimates = []
    with threadpool_limits(limits=1):
        for seed in range(42, 47):
            learner_options = {
                "max_iter": 60,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 30,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "random_state": seed,
            }
            if randomized:
                propensity = _ConstantPropensity(treatment_rate)
            else:
                propensity = HistGradientBoostingClassifier(**learner_options)
            model = IRM(
                data,
                ml_g=HistGradientBoostingRegressor(**learner_options),
                ml_m=propensity,
                n_folds=5,
                random_state=seed,
                n_jobs=1,
                store_diagnostics=False,
                overlap_policy="drop",
                overlap_threshold=0.01,
                normalize_ipw=False,
            ).fit()
            if randomized:
                assert np.all(model.m_hat_ == treatment_rate)
            result = model.estimate(score="ATE", alpha=ALPHA)
            lower, upper = result.ci_lower_absolute, result.ci_upper_absolute
            logger.info(
                "%s seed=%d ATE=%.8g, 95%% CI=[%.8g, %.8g], overlap dropped=%d",
                name, seed, result.value, lower, upper, model.overlap_n_dropped_,
            )
            assert np.isfinite(result.value)
            estimates.append(result.value)
            del result, model

    median = float(np.median(estimates))
    tolerance = 0.10 * abs(published_ate)
    lower_bound, upper_bound = published_ate - tolerance, published_ate + tolerance
    relative_error = abs(median - published_ate) / abs(published_ate)
    logger.info(
        "%s empirical ATE median=%.8g, published ATE=%.8g, relative error=%.4f%%, "
        "agreement band=[%.8g, %.8g]",
        name, median, published_ate, 100 * relative_error, lower_bound, upper_bound,
    )
    assert lower_bound <= median <= upper_bound, (
        f"{name}: median ATE {median:.8g} is outside the 10% agreement band "
        f"[{lower_bound:.8g}, {upper_bound:.8g}] around {published_ate:.8g}"
    )
