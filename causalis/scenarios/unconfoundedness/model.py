r"""
Cross-fitted IRM for binary and one-hot treatments, with ATE, ATTE, GATE and GATET scores.
https://github.com/DoubleML/doubleml-for-py/blob/main/doubleml/irm/irm.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import warnings
from datetime import datetime
from typing import Any, Dict, Optional, Tuple, List

from joblib import Parallel, delayed
from sklearn.base import clone, BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted
from scipy.stats import norm, t as student_t

try:
    from catboost import CatBoostClassifier, CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

from causalis.dgp.causaldata import CausalData
from causalis.data_contracts.causal_diagnostic_data import (
    UnconfoundednessDiagnosticData,
)
from causalis.data_contracts.causal_estimate import CausalEstimate
from causalis.data_contracts.gate_estimate import GateEstimate
from causalis.data_contracts.multicausaldata import MultiCausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts.multi_gate_estimate import MultiGateEstimate
from ._feature_importance import _extract_native_feature_importance, _summarize_fold_feature_importances
from ._multi_irm import MultiTreatmentIRM
from ._irm_results import _IRMResultsMixin
from causalis.scenarios.gate.model import (
    estimate_gate_from_irm,
    estimate_gatet_from_irm,
)
from causalis.scenarios.unconfoundedness._diagnostic_utils import (
    _build_irm_estimate_diagnostic_data,
)
from causalis.scenarios.unconfoundedness._score_utils import (
    _compute_ipw_components as _compute_irm_ipw_components,
    _ipw_residual_signal,
    _normalize_ipw_terms as _normalize_irm_ipw_terms,
    _resolve_irm_weights,
    _use_normalized_ipw as _use_normalized_irm_ipw,
)
from causalis.scenarios.unconfoundedness._utils import (
    _apply_overlap_policy,
    _is_binary,
    _predict_outcome_mean,
    _predict_prob_or_value,
    _safe_is_classifier,
    _validate_overlap_config,
)


# IRMResults removed, functionality replaced by CausalEstimate


class IRM(_IRMResultsMixin, BaseEstimator):
    r"""Interactive Regression Model (IRM) with cross-fitting using CausalData.

    Parameters
    ----------
    data : CausalData or MultiCausalData, optional
        Data container with outcome, confounders and either a binary treatment
        or one-hot treatment columns including an explicit control. One-hot
        ATE/ATTE estimates compare each active arm with the control, in
        ``data.treatment_names[1:]`` order. Legacy MultiCausalData is accepted.
        Supply the data here or in ``fit()``.
        Declaring ``data.cluster_name`` automatically enables one-way clustered
        cross-fitting and inference for ATE/ATTE. All rows of a cluster stay in
        one fold. Clustered inference, custom weights and dropping for overlap
        currently require a scalar binary treatment.
    ml_g : estimator, optional
        Learner for E[Y|X,D]. For a classifier the conditional mean is the
        average numeric outcome label weighted by its predicted probability.
        When CatBoost is available, the default is a CatBoost classifier for
        binary outcomes or a CatBoost regressor otherwise.
    ml_m : estimator, optional
        Learner for the treatment propensity. Classifiers must provide
        ``predict_proba()``. Scalar binary treatment also supports other
        estimators that return propensity estimates through ``predict()``.
        One-hot treatment requires a probabilistic classifier for all arms.
        Defaults to a CatBoost classifier when available.
    n_folds : int, default 4
        Number of cross-fitting folds. The legacy MultiTreatmentIRM entry point
        retains its default of five.
    n_rep : int, default 1
        Number of repetitions of sample splitting. Currently only 1 is supported.
    normalize_ipw : bool, default False
        Whether to normalize IPW terms within the score. Applied to ATE only.
        For ATTE, normalization is ignored to preserve the canonical ATTE EIF.
    overlap_policy : {"clip", "drop"}, default "clip"
        For scalar binary treatment, ``"clip"`` bounds propensity scores to
        ``[overlap_threshold, 1 - overlap_threshold]``. With ``"drop"``, rows
        are retained only if their cross-fitted propensity lies strictly
        between those bounds. One-hot treatment uses ``"clip"`` with the
        simplex projection described under ``overlap_threshold``.
    overlap_threshold : float, default 1e-2
        Boundary used by the overlap policy. Must be finite and in ``[0, 0.5)``.
        For either encoding, clipping with threshold zero requires all fitted
        propensities to lie strictly between zero and one.
        With K one-hot columns the threshold must be below 1/K. Propensities
        are projected onto the simplex with each probability at least this threshold.
    weights : Optional[np.ndarray or Dict], default None
        Optional weights.
        - If array of shape (n,), used as ATE weights (w). Assumed E[w|X] = w.
        - If dict, can contain 'weights' (w) and 'weights_bar' (E[w|X]).
        - For ATTE, computed internally (w=D/P(D=1), w_bar=m(X)/P(D=1)).
        If weights depend on treatment or outcome, supply E[w|X] for the
        residual correction in the weighted score and for sensitivity analysis.
    relative_baseline_min : float, default 1e-8
        Minimum absolute baseline value used for relative effects. If |mu_c| is below this
        threshold, relative estimates are set to NaN with a warning.
    random_state : Optional[int], default None
        Random seed for fold creation.
    n_jobs : int, default 1
        Number of parallel jobs for fold-level cross-fitting.
        Use `-1` to use all available CPUs.
        Practical guidance:
        - Start with `n_jobs=1` for stable, low-contention defaults.
        - Increase to `n_jobs=2/4/-1` when cross-fitting is the bottleneck.
        - If nuisance learners are already multithreaded (e.g. CatBoost with
          `thread_count=-1`), keep `n_jobs=1` or set learner threads to `1`
          to avoid CPU oversubscription.
        - On shared machines, prefer a bounded value (for example `2` or `4`)
          instead of `-1`.
    store_diagnostics : bool, default True
        Whether to retain the confounder matrix, raw propensities, diagnostic
        fold labels, and compact native feature importances after ``fit()``.
        Both settings retain the fit-time outcomes, treatment assignments, and
        effective nuisance predictions for estimation, as well as the original
        full-sample fold assignments for sensitivity benchmark refits.
        When enabled, supported native feature-importance sources are learner
        ``feature_importances_``, ``coef_``, and CatBoost
        ``get_feature_importance()``.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    >>> from causalis.dgp import obs_linear_26_dataset
    >>> from causalis.scenarios.unconfoundedness.model import IRM
    >>> data = obs_linear_26_dataset(
    ...     n=1000,
    ...     seed=3141,
    ...     include_oracle=False,
    ...     return_causal_data=True,
    ... )
    >>> ml_g = RandomForestRegressor(
    ...     n_estimators=200,
    ...     max_depth=6,
    ...     min_samples_leaf=5,
    ...     random_state=3141,
    ... )
    >>> ml_m = RandomForestClassifier(
    ...     n_estimators=200,
    ...     max_depth=6,
    ...     min_samples_leaf=5,
    ...     random_state=3141,
    ... )
    >>> irm = IRM(data=data, ml_g=ml_g, ml_m=ml_m, n_folds=3, random_state=3141)
    >>> ate = irm.fit().estimate(score="ATE")
    >>> ate.summary()  # doctest: +SKIP
    >>> atte = irm.estimate(score="ATTE")
    >>> atte.value  # doctest: +SKIP

    Notes
    -----
    For one-hot treatment, see ``MultiTreatmentIRM`` for the scores used for
    each comparison with the control. The derivation below is for scalar binary
    treatment. Let :math:`W = (Y, D, X)` with :math:`D \in \{0, 1\}` and define

    .. math::

        g_0(d, x) = \mathbb{E}[Y \mid D=d, X=x], \qquad
        m_0(x) = \mathbb{P}(D=1 \mid X=x).

    Under conditional ignorability and overlap,

    .. math::

        (Y(0), Y(1)) \perp D \mid X, \qquad 0 < m_0(X) < 1 \ \text{a.s.},

    the target functionals are identified as

    .. math::

        \theta_0^{ATE} = \mathbb{E}[g_0(1, X) - g_0(0, X)]

    and

    .. math::

        \theta_0^{ATTE} = \mathbb{E}[g_0(1, X) - g_0(0, X) \mid D=1].

    This implementation cross-fits three nuisance objects:
    :math:`\hat g_1(x) \approx \mathbb{E}[Y \mid D=1, X=x]`,
    :math:`\hat g_0(x) \approx \mathbb{E}[Y \mid D=0, X=x]`, and
    :math:`\hat m(x) \approx \mathbb{P}(D=1 \mid X=x)`.
    By default, propensities are clipped via

    .. math::

        \tilde m(x) = \min\{1-\varepsilon, \max(\hat m(x), \varepsilon)\},

    where :math:`\varepsilon =` ``overlap_threshold``. With
    ``overlap_policy="drop"``, rows with raw cross-fitted propensity outside
    :math:`(\varepsilon, 1-\varepsilon)` are removed from the estimation and
    diagnostic sample instead. The resulting estimand is therefore defined on
    the retained overlap sample.

    Estimation solves the sample moment equation

    .. math::

        \mathbb{E}_n[\psi_a(W_i; \hat\eta)\theta + \psi_b(W_i; \hat\eta)] = 0,

    giving the closed-form estimator

    .. math::

        \hat\theta = -\frac{\mathbb{E}_n[\psi_b(W_i; \hat\eta)]}
        {\mathbb{E}_n[\psi_a(W_i; \hat\eta)]}.

    For both ATE and ATTE, the orthogonal score component used here is

    .. math::

        \psi_b =
        w \, (\hat g_1(X) - \hat g_0(X))
        + \bar w
        \left[
        (Y - \hat g_1(X)) \frac{D}{\tilde m(X)}
        -
        (Y - \hat g_0(X)) \frac{1-D}{1-\tilde m(X)}
        \right].

    The score derivative accounts for the estimated mean of the target weights:

    .. math::

        \psi_a = -w.

    The corresponding weights are

    .. math::

        w = \bar w = 1 \quad \text{for unweighted ATE},

    while for ATTE this implementation uses normalized treated weights

    .. math::

        w_i = \frac{D_i}{\mathbb{E}_n[D]}, \qquad
        \bar w_i = \frac{\tilde m(X_i)}{\mathbb{E}_n[D]}.

    If ``normalize_ipw=True``, the inverse-probability factors
    :math:`D / \tilde m(X)` and :math:`(1-D) / (1-\tilde m(X))` are additionally
    stabilized by their sample means (a Hajek-style normalization). This option
    is applied to ATE only; for ATTE it is intentionally ignored to preserve the
    canonical ATTE efficient influence function used by the estimator. For
    normalized ATE inference, each normalized residual term also includes
    the influence of its arm-specific empirical denominator.

    With a cluster column, let :math:`f_i` denote the estimated row influence
    function, :math:`n` the retained row count, and :math:`G` the retained cluster
    count. One-way CR1 inference uses

    .. math::

        \widehat{\mathrm{Var}}(\hat\theta)
        = \frac{G}{G-1}\frac{1}{n^2}
          \sum_{g=1}^{G}\left(\sum_{i\in g}f_i\right)^2.

    Confidence intervals and p-values use Student's t distribution with
    :math:`G-1` degrees of freedom. Relative effects use the same covariance
    estimator for their joint delta-method influence function and baseline
    guard. ATTE baseline inference accounts for the estimated treated share.
    The observation-weighted moment equation is unchanged; unequal cluster
    counts across folds can therefore differ from DoubleML's fold-weighted
    cluster implementation. Clustered GATE/GATET are not yet implemented.
    """

    # Older pickled binary estimators predate the optional one-hot backend.
    _one_hot_model: MultiTreatmentIRM | None = None

    def __init__(
        self,
        data: CausalData | MultiCausalData | None = None,
        ml_g: Any = None,
        ml_m: Any = None,
        *,
        n_folds: int = 4,
        n_rep: int = 1,
        normalize_ipw: bool = False,
        overlap_policy: str = "clip",
        overlap_threshold: float = 1e-2,
        weights: Optional[np.ndarray | Dict[str, Any]] = None,
        relative_baseline_min: float = 1e-8,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        store_diagnostics: bool = True,
    ) -> None:
        """Initialize the estimator and validate configuration options."""
        self.data = data
        self.ml_g = ml_g
        self.ml_m = ml_m
        self._ml_g_is_default = False
        self._ml_m_is_default = False
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.score = "ATE"
        self.normalize_ipw = bool(normalize_ipw)
        self.overlap_policy, self.overlap_threshold = _validate_overlap_config(
            overlap_policy,
            overlap_threshold,
        )
        self.weights = weights
        self.relative_baseline_min = float(relative_baseline_min)
        self.random_state = random_state
        self.n_jobs = int(n_jobs)
        self.store_diagnostics = bool(store_diagnostics)
        self.normalize_ipw_effective_ = bool(normalize_ipw)
        self._X = None
        self._y = None
        self._d = None
        self._fit_index_ = None
        self._fit_row_index_ = None
        self._fit_store_diagnostics_ = bool(store_diagnostics)
        self._fit_sample_fingerprint_ = None
        self.folds_ = None
        self._full_sample_folds_ = None
        self._fixed_fold_assignments_ = None
        self.m_hat_raw_ = None
        self.overlap_mask_ = None
        self.overlap_n_dropped_ = 0
        self.feature_importance_ = None
        self.cluster_codes_ = None
        self.n_clusters_ = None
        self.n_clusters_fit_ = None
        self._fit_cluster_name_ = None

        # Initialize default learners if not provided
        if HAS_CATBOOST and not self._uses_one_hot_input():
            if self.ml_m is None:
                self.ml_m = CatBoostClassifier(
                    thread_count=-1,
                    logging_level='Silent',
                    allow_writing_files=False,
                    random_seed=self.random_state,
                )
                self._ml_m_is_default = True
            if self.ml_g is None and self.data is not None:
                y_is_binary = False
                try:
                    if isinstance(self.data, (CausalData, MultiCausalData)):
                        y_tmp = self.data.df[self.data.outcome_name].to_numpy()
                    else:
                        y_tmp = self.data.get_df()[self.data.outcome.name].to_numpy()
                    y_is_binary = _is_binary(y_tmp)
                except (AttributeError, KeyError, ValueError):
                    pass

                if y_is_binary:
                    self.ml_g = CatBoostClassifier(
                        thread_count=-1,
                        logging_level='Silent',
                        allow_writing_files=False,
                        random_seed=self.random_state,
                    )
                else:
                    self.ml_g = CatBoostRegressor(
                        thread_count=-1,
                        logging_level='Silent',
                        allow_writing_files=False,
                        random_seed=self.random_state,
                    )
                self._ml_g_is_default = True

        # If ml_g is still None and HAS_CATBOOST is True, it means data was not provided.
        # It will be initialized in fit().
        if not np.isfinite(self.relative_baseline_min) or self.relative_baseline_min < 0.0:
            raise ValueError("relative_baseline_min must be finite and non-negative.")
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer.")

    # --------- Helpers ---------
    def _uses_one_hot_input(self) -> bool:
        return isinstance(self.data, (CausalData, MultiCausalData)) and len(self.data.treatment_names) > 1

    def __getattr__(self, name: str) -> Any:
        """Expose the fitted one-hot state without duplicating fitted arrays."""
        backend = self._one_hot_model
        if backend is not None and name in vars(backend):
            return vars(backend)[name]
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "m_hat_")

    def __sklearn_clone__(self) -> "IRM":
        estimator = super().__sklearn_clone__()
        # A clone can subsequently fit a different treatment or outcome type.
        # Keep automatic learners selectable when that data becomes available.
        for name in ("ml_g", "ml_m"):
            if getattr(self, f"_{name}_is_default"):
                setattr(estimator, name, None)
                setattr(estimator, f"_{name}_is_default", True)
        return estimator

    def set_params(self, **params: Any) -> "IRM":
        super().set_params(**params)
        for name in ("ml_g", "ml_m"):
            if any(key.partition("__")[0] == name for key in params):
                setattr(self, f"_{name}_is_default", False)
        return self

    def _fit_one_hot(self) -> None:
        """Fit one multiclass propensity and one outcome regression per arm."""
        self.overlap_policy, self.overlap_threshold = _validate_overlap_config(
            self.overlap_policy, self.overlap_threshold,
        )
        if self.overlap_policy != "clip":
            raise ValueError("One-hot IRM requires overlap_policy='clip'.")
        if self.weights is not None:
            raise ValueError("Custom weights are supported only for scalar binary treatment.")
        if self._fixed_fold_assignments_ is not None:
            raise ValueError("Fixed fold assignments are supported only for scalar binary treatment.")
        backend = MultiTreatmentIRM(
            data=self.data,
            ml_g=None if self._ml_g_is_default else self.ml_g,
            ml_m=None if self._ml_m_is_default else self.ml_m,
            n_folds=self.n_folds, n_rep=self.n_rep, normalize_ipw=self.normalize_ipw,
            trimming_threshold=self.overlap_threshold, random_state=self.random_state,
            n_jobs=self.n_jobs, store_diagnostics=self.store_diagnostics,
        )
        backend._model_name = "IRM"
        backend.relative_baseline_min = self.relative_baseline_min
        backend.fit()
        # A refit may switch modes. Keep configuration here and the fitted
        # state on exactly one estimator, including optional diagnostic arrays.
        config = set(self._get_param_names()) | {"_ml_g_is_default", "_ml_m_is_default"}
        for name in vars(backend).keys() - config:
            self.__dict__.pop(name, None)
        self.ml_g, self.ml_m = backend.ml_g, backend.ml_m
        self._ml_g_is_default = backend._ml_g_is_default
        self._ml_m_is_default = backend._ml_m_is_default
        self._one_hot_model = backend

    def _treatment_name(self) -> str:
        """Resolve the scalar role before retrieving potentially wide treatment data."""
        if isinstance(self.data, CausalData):
            return self.data.treatment_name
        return self.data.treatment.name

    def _check_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Check and prepare data for IRM.

        Ensures treatment is binary, confounders are present, and returns relevant arrays.

        Returns
        -------
        X : np.ndarray
            Confounders matrix.
        y : np.ndarray
            Outcome array.
        d : np.ndarray
            Treatment array.
        y_is_binary : bool
            Whether the outcome is binary.
        """
        treatment_name = self._treatment_name()
        df = self.data.df if isinstance(self.data, CausalData) else self.data.get_df()
        y = df[self.data.outcome.name].to_numpy(dtype=float, copy=False)
        d = df[treatment_name].to_numpy(copy=False)
        # Ensure binary 0/1
        if df[treatment_name].dtype == bool:
            d = d.astype(int)
        if not _is_binary(d):
            raise ValueError("Treatment must be binary 0/1 or boolean.")
        d = d.astype(int)

        x_cols = list(self.data.confounders)
        if len(x_cols) == 0:
            raise ValueError("CausalData must include non-empty confounders.")
        X = df[x_cols].to_numpy(dtype=float, copy=False)

        y_is_binary = _is_binary(y)
        return X, y, d, y_is_binary

    def _initialize_default_learners_for_fit(self, y_is_binary: bool) -> None:
        """Initialize default learners if missing and CatBoost is available."""
        if not HAS_CATBOOST:
            return
        if self.ml_m is None:
            self.ml_m = CatBoostClassifier(
                thread_count=-1,
                logging_level='Silent',
                allow_writing_files=False,
                random_seed=self.random_state,
            )
            self._ml_m_is_default = True
        if self.ml_g is None or (
            self._ml_g_is_default and _safe_is_classifier(self.ml_g) != y_is_binary
        ):
            if y_is_binary:
                self.ml_g = CatBoostClassifier(
                    thread_count=-1,
                    logging_level='Silent',
                    allow_writing_files=False,
                    random_seed=self.random_state,
                )
            else:
                self.ml_g = CatBoostRegressor(
                    thread_count=-1,
                    logging_level='Silent',
                    allow_writing_files=False,
                    random_seed=self.random_state,
                )
            self._ml_g_is_default = True

    def _configure_default_learner_parallelism(self) -> None:
        """Avoid oversubscribing CPUs when fold-level parallelism is enabled."""
        if self.n_jobs == 1 or not HAS_CATBOOST:
            return

        for estimator, is_default in (
            (self.ml_g, self._ml_g_is_default),
            (self.ml_m, self._ml_m_is_default),
        ):
            if not is_default or estimator is None:
                continue
            if not hasattr(estimator, "get_params") or not hasattr(
                estimator, "set_params"
            ):
                continue
            params = estimator.get_params(deep=False)
            if params.get("thread_count", None) == -1:
                estimator.set_params(thread_count=1)

    def _ensure_learners_available(self) -> None:
        """Ensure nuisance learners are configured."""
        if self.ml_g is None or self.ml_m is None:
            raise ValueError(
                "ml_g and ml_m must be provided (either as defaults or in __init__)."
            )

    def _validate_fit_config(self, y_is_binary: bool) -> None:
        """Validate IRM fit-time configuration."""
        # Enforce valid propensity model: must expose predict_proba when classifier
        if _safe_is_classifier(self.ml_m) and not hasattr(self.ml_m, "predict_proba"):
            raise ValueError(
                "ml_m must support predict_proba() to produce valid propensity probabilities."
            )
        if _safe_is_classifier(self.ml_g) and not hasattr(self.ml_g, "predict_proba"):
            raise ValueError(
                "ml_g is a classifier but does not expose predict_proba(). Use a probabilistic classifier or calibrate it."
            )

        if self.n_rep != 1:
            raise NotImplementedError("IRM currently supports n_rep=1 only.")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        self.overlap_policy, self.overlap_threshold = _validate_overlap_config(
            self.overlap_policy,
            self.overlap_threshold,
        )

    def _should_collect_feature_importance(self) -> bool:
        """Return whether native feature importances should be collected."""
        return bool(self.store_diagnostics)

    _extract_native_feature_importance = staticmethod(_extract_native_feature_importance)

    def _summarize_fold_feature_importances(self, fold_importances, *, n_features):
        return _summarize_fold_feature_importances(
            list(self.data.confounders), ["m", "g0", "g1"], fold_importances, n_features=n_features,
        )

    def _validate_treatment_support(self, d: np.ndarray) -> None:
        """Ensure both treatment arms support the selected cross-fitting scheme."""
        class_counts = np.bincount(d, minlength=2)
        if np.any(class_counts == 0):
            missing = np.where(class_counts == 0)[0].tolist()
            raise RuntimeError(
                f"Missing treatment classes in data: {missing}. Need support for both treatment arms."
            )
        if self.cluster_codes_ is not None:
            if self.n_folds > self.n_clusters_fit_:
                raise ValueError(
                    f"n_folds={self.n_folds} exceeds the number of clusters="
                    f"{self.n_clusters_fit_}. Reduce n_folds."
                )
            sizes = np.bincount(self.cluster_codes_, minlength=self.n_clusters_fit_)
            treated = np.bincount(
                self.cluster_codes_, weights=d, minlength=self.n_clusters_fit_
            )
            if np.count_nonzero(treated) < 2 or np.count_nonzero(sizes - treated) < 2:
                raise ValueError(
                    "Cluster cross-fitting requires at least two clusters containing "
                    "each treatment arm so every training split can contain both arms."
                )
            return
        min_class_count = int(class_counts.min())
        if self.n_folds > min_class_count:
            raise ValueError(
                f"n_folds={self.n_folds} exceeds minimum treatment class count={min_class_count}. "
                "Reduce n_folds or collect more data."
            )

    def _factorize_current_clusters(self, n: int) -> Optional[np.ndarray]:
        """Encode observed labels without sorting or retaining object labels."""
        if getattr(self.data, "cluster_name", None) is None:
            return None
        labels = self.data.cluster
        if len(labels) != n:
            raise ValueError("Cluster identifiers must match the fitted sample size.")
        try:
            codes, _ = pd.factorize(labels, sort=False)
        except TypeError as exc:
            raise ValueError("Cluster identifiers must be hashable.") from exc
        if np.any(codes < 0):
            raise ValueError("Cluster identifiers must be non-missing.")
        if codes.size == 0 or int(codes.max()) < 1:
            raise ValueError("Cluster inference requires at least two observed clusters.")
        codes.setflags(write=False)
        return codes

    def _store_fit_clusters(self, n: int) -> None:
        """Snapshot cluster membership independently of optional diagnostics."""
        self.cluster_codes_ = self._factorize_current_clusters(n)
        self._fit_cluster_name_ = getattr(self.data, "cluster_name", None)
        self.n_clusters_fit_ = (
            int(self.cluster_codes_.max()) + 1
            if self.cluster_codes_ is not None else None
        )
        self.n_clusters_ = self.n_clusters_fit_

    def _make_fold_assignments(self, X: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Build and preflight folds while retaining only one row-level vector."""
        n = len(d)
        fixed_folds = getattr(self, "_fixed_fold_assignments_", None)
        if fixed_folds is not None:
            folds = np.asarray(fixed_folds, dtype=int).ravel()
            if folds.size != n:
                raise ValueError(
                    "Fixed fold assignments must match the fitted sample size. "
                    f"Got {folds.size} and {n}."
                )
            if not np.array_equal(np.unique(folds), np.arange(self.n_folds)):
                raise ValueError(
                    "Fixed fold assignments must contain every fold id from 0 to "
                    f"{self.n_folds - 1}."
                )
            folds = folds.copy()
        elif self.cluster_codes_ is None:
            folds = np.empty(n, dtype=int)
            splitter = StratifiedKFold(
                n_splits=self.n_folds, shuffle=True, random_state=self.random_state
            )
            for fold_id, (_, test_idx) in enumerate(splitter.split(X, d)):
                folds[test_idx] = fold_id
        else:
            cluster_folds = np.empty(self.n_clusters_fit_, dtype=int)
            splitter = KFold(
                n_splits=self.n_folds, shuffle=True, random_state=self.random_state
            )
            for fold_id, (_, test_codes) in enumerate(
                splitter.split(np.empty(self.n_clusters_fit_))
            ):
                cluster_folds[test_codes] = fold_id
            folds = cluster_folds[self.cluster_codes_]

        if self.cluster_codes_ is not None:
            cluster_folds = np.full(self.n_clusters_fit_, self.n_folds, dtype=int)
            np.minimum.at(cluster_folds, self.cluster_codes_, folds)
            if np.any(cluster_folds[self.cluster_codes_] != folds):
                raise ValueError("Fixed fold assignments must not split a cluster across folds.")
            test_sizes = np.bincount(folds, minlength=self.n_folds)
            test_treated = np.bincount(folds, weights=d, minlength=self.n_folds)
            train_treated = float(np.sum(d)) - test_treated
            train_control = float(n - np.sum(d)) - (test_sizes - test_treated)
            invalid = np.flatnonzero((train_treated == 0) | (train_control == 0))
            if invalid.size:
                raise ValueError(
                    "Cluster cross-fitting training splits must contain both treatment "
                    f"arms; invalid fold ids: {invalid.tolist()}. Change random_state or "
                    "increase n_folds up to the number of clusters; for fixed folds, "
                    "provide assignments with both arms in every training split."
                )
        return folds

    def _compute_sample_fingerprint(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
        cluster_codes: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Build a compact fingerprint for the fitted sample order and contents."""
        if self.data is None or not hasattr(self.data, "df"):
            raise RuntimeError(
                "CausalData must be available to fingerprint the fitted sample."
            )

        fingerprint = {
            "n_obs": int(len(y)),
            "index_hash": self._hash_index(self.data.df.index),
            "x_hash": self._hash_array(X, dtype=float),
            "y_hash": self._hash_array(y, dtype=float),
            "d_hash": self._hash_array(d, dtype=int),
        }
        if getattr(self.data, "cluster_name", None) is not None:
            if cluster_codes is None:
                cluster_codes = self._factorize_current_clusters(len(y))
            fingerprint.update(
                cluster_name=self.data.cluster_name,
                cluster_hash=self._hash_array(cluster_codes, dtype=int),
            )
        return fingerprint

    def _validate_current_data_matches_fit(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
    ) -> None:
        """Reject fallback reloads when the underlying CausalData changed after fit."""
        expected_n = int(self.g0_hat_.shape[0])
        if len(y) != expected_n:
            raise RuntimeError(
                "Current data does not match the fitted nuisance predictions. "
                "Refit the model with matching data."
            )

        fingerprint = getattr(self, "_fit_sample_fingerprint_", None)
        if fingerprint is None:
            return

        current = self._compute_sample_fingerprint(X=X, y=y, d=d)
        if current != fingerprint:
            raise RuntimeError(
                "Current data does not match the fitted nuisance predictions. "
                "The underlying CausalData changed after fit(); refit the model."
            )

    def _compute_ipw_components(
        self,
        *,
        d: np.ndarray,
        m_hat: np.ndarray,
        score: Optional[str] = None,
        warn: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute IPW terms plus Riesz-compatible inverse propensity factors."""
        return _compute_irm_ipw_components(
            d=d,
            m_hat=m_hat,
            normalize_ipw=self.normalize_ipw,
            score=score,
            warn=warn,
        )

    def _fit_outcome_nuisance_for_treatment(
        self,
        *,
        treatment_value: int,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        d_tr: np.ndarray,
        X_te: np.ndarray,
        y_is_binary: bool,
        empty_group_error: str,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit one outcome nuisance model (g0 or g1) and predict on test fold."""
        model_g = clone(self.ml_g)
        mask = d_tr == treatment_value
        if not np.any(mask):
            raise RuntimeError(empty_group_error)
        X_g, y_g = X_tr[mask], y_tr[mask]
        if (y_is_binary or _safe_is_classifier(model_g)) and np.all(y_g == y_g[0]):
            return np.full(X_te.shape[0], float(y_g[0]), dtype=float), None
        model_g.fit(X_g, y_g)
        pred = _predict_outcome_mean(model_g, X_te, y_is_binary=y_is_binary)
        if y_is_binary:
            pred = np.clip(pred, 1e-12, 1 - 1e-12)
        importance = None
        if self._should_collect_feature_importance():
            importance = self._extract_native_feature_importance(
                model_g,
                n_features=X_tr.shape[1],
            )
        return pred, importance

    def _fit_nuisances_for_fold(
        self,
        *,
        fold_id: int,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
        y_is_binary: bool,
    ) -> Tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[Dict[str, Optional[np.ndarray]]],
    ]:
        """Fit nuisance models for one fold and return held-out predictions."""
        X_tr, y_tr, d_tr = X[train_idx], y[train_idx], d[train_idx]
        X_te = X[test_idx]

        g0_te, g0_importance = self._fit_outcome_nuisance_for_treatment(
            treatment_value=0,
            X_tr=X_tr,
            y_tr=y_tr,
            d_tr=d_tr,
            X_te=X_te,
            y_is_binary=y_is_binary,
            empty_group_error=(
                "IRM: A CV fold has no controls in the training split. "
                "This violates the IRM nuisance definition. "
                "Consider reducing n_folds or increasing sample size."
            ),
        )

        g1_te, g1_importance = self._fit_outcome_nuisance_for_treatment(
            treatment_value=1,
            X_tr=X_tr,
            y_tr=y_tr,
            d_tr=d_tr,
            X_te=X_te,
            y_is_binary=y_is_binary,
            empty_group_error=(
                "IRM: A CV fold has no treated units in the training split. "
                "This violates the IRM nuisance definition. "
                "Consider reducing n_folds or increasing sample size."
            ),
        )

        model_m = clone(self.ml_m)
        model_m.fit(X_tr, d_tr)
        m_te = _predict_prob_or_value(model_m, X_te, is_propensity=True)
        m_importance = None
        if self._should_collect_feature_importance():
            m_importance = self._extract_native_feature_importance(
                model_m,
                n_features=X_tr.shape[1],
            )

        fold_importance = None
        if self._should_collect_feature_importance():
            fold_importance = {
                "m": m_importance,
                "g0": g0_importance,
                "g1": g1_importance,
            }

        return fold_id, test_idx, g0_te, g1_te, m_te, fold_importance

    def _cross_fit_nuisances(
        self,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
        y_is_binary: bool,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[Dict[str, Any]],
    ]:
        """Run cross-fitting and return nuisance predictions and fold ids."""
        n = X.shape[0]
        g0_hat = np.full(n, np.nan, dtype=float)
        g1_hat = np.full(n, np.nan, dtype=float)
        m_hat = np.full(n, np.nan, dtype=float)
        folds = self._make_fold_assignments(X, d)
        fold_importances: List[Optional[Dict[str, Optional[np.ndarray]]]] = []
        # Generate row index pairs on demand rather than retaining O(n * n_folds)
        # indices. Parallel dispatch bounds the number of in-flight training sets.
        splits = (
            (np.flatnonzero(folds != fold_id), np.flatnonzero(folds == fold_id))
            for fold_id in range(self.n_folds)
        )

        if self.n_jobs == 1:
            fold_results = [
                self._fit_nuisances_for_fold(
                    fold_id=i,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    X=X,
                    y=y,
                    d=d,
                    y_is_binary=y_is_binary,
                )
                for i, (train_idx, test_idx) in enumerate(splits)
            ]
        else:
            fold_results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(self._fit_nuisances_for_fold)(
                    fold_id=i,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    X=X,
                    y=y,
                    d=d,
                    y_is_binary=y_is_binary,
                )
                for i, (train_idx, test_idx) in enumerate(splits)
            )

        for fold_id, test_idx, g0_te, g1_te, m_te, fold_importance in fold_results:
            folds[test_idx] = fold_id
            g0_hat[test_idx] = g0_te
            g1_hat[test_idx] = g1_te
            m_hat[test_idx] = m_te
            if self._should_collect_feature_importance():
                fold_importances.append(fold_importance)

        feature_importance = None
        if self._should_collect_feature_importance():
            feature_importance = self._summarize_fold_feature_importances(
                fold_importances,
                n_features=X.shape[1],
            )

        return g0_hat, g1_hat, m_hat, folds, feature_importance

    def _store_cross_fitted_predictions(
        self,
        g0_hat: np.ndarray,
        g1_hat: np.ndarray,
        m_hat: np.ndarray,
        folds: np.ndarray,
        feature_importance: Optional[Dict[str, Any]],
    ) -> None:
        """Validate and store cross-fitted nuisance predictions."""
        if not all(np.isfinite(pred).all() for pred in (m_hat, g0_hat, g1_hat)):
            raise RuntimeError("Cross-fitted predictions must contain only finite values.")

        full_sample_folds = np.asarray(folds, dtype=int).ravel()
        if full_sample_folds.size != np.asarray(m_hat).size:
            raise RuntimeError("Cross-fitting fold assignments have inconsistent length.")
        # Sensitivity benchmark refits need the original fold assignment even
        # when overlap_policy='drop' later removes rows from the estimation
        # sample. This private cache is intentionally independent of the
        # diagnostics storage setting; ``folds_`` keeps its existing semantics.
        self._full_sample_folds_ = full_sample_folds.copy()

        m_policy, overlap_mask = _apply_overlap_policy(
            m_hat,
            policy=self.overlap_policy,
            threshold=self.overlap_threshold,
        )
        overlap_mask = np.asarray(overlap_mask, dtype=bool).ravel()
        if overlap_mask.size != np.asarray(m_hat).size:
            raise RuntimeError("Overlap mask has inconsistent length.")

        self.overlap_mask_ = overlap_mask.copy()
        self.overlap_n_dropped_ = int(overlap_mask.size - int(np.sum(overlap_mask)))

        raw_m_hat = np.asarray(m_hat, dtype=float).ravel()
        self._fit_overlap_policy_ = self.overlap_policy
        self._fit_overlap_threshold_ = self.overlap_threshold
        self.overlap_n_clipped_ = (
            int(np.count_nonzero(raw_m_hat != m_policy))
            if self.overlap_policy == "clip" else 0
        )
        if self.overlap_policy == "drop":
            if not np.any(overlap_mask):
                raise ValueError(
                    "overlap_policy='drop' removed all observations. "
                    "Lower overlap_threshold or use overlap_policy='clip'."
                )
            if self.cluster_codes_ is not None:
                kept_codes = self.cluster_codes_[overlap_mask]
                observed = np.bincount(
                    kept_codes, minlength=self.n_clusters_fit_
                ) > 0
                self.n_clusters_ = int(np.count_nonzero(observed))
                if self.n_clusters_ < 2:
                    raise ValueError(
                        "overlap_policy='drop' must retain at least two clusters "
                        "for cluster-robust inference."
                    )
                # Recode using integer membership, without hashing labels again.
                self.cluster_codes_ = (np.cumsum(observed) - 1)[kept_codes]
                self.cluster_codes_.setflags(write=False)
            if self._y is not None:
                self._y = self._y[overlap_mask]
            if self._d is not None:
                self._d = self._d[overlap_mask]
                n_treated = int(np.sum(self._d == 1))
                n_control = int(np.sum(self._d == 0))
                if n_treated == 0 or n_control == 0:
                    raise ValueError(
                        "overlap_policy='drop' must retain at least one treated "
                        "and one control observation."
                    )
            if self._X is not None:
                self._X = self._X[overlap_mask]
            if self._fit_index_ is not None:
                self._fit_index_ = pd.Index(self._fit_index_[overlap_mask], name=self._fit_index_.name)
            if self._fit_row_index_ is not None:
                self._fit_row_index_ = pd.Index(
                    self._fit_row_index_[overlap_mask],
                    name=self._fit_row_index_.name,
                )
            g0_hat = np.asarray(g0_hat, dtype=float).ravel()[overlap_mask]
            g1_hat = np.asarray(g1_hat, dtype=float).ravel()[overlap_mask]
            folds = full_sample_folds[overlap_mask]
            raw_m_hat = raw_m_hat[overlap_mask]
        else:
            folds = full_sample_folds

        self.g0_hat_ = g0_hat
        self.g1_hat_ = g1_hat
        self.m_hat_ = m_policy
        if self.store_diagnostics:
            self.folds_ = folds
            self.m_hat_raw_ = raw_m_hat.copy()
            self.feature_importance_ = feature_importance
        else:
            self.folds_ = None
            self.m_hat_raw_ = None
            self.feature_importance_ = None

    def _store_fit_sample(self, X: np.ndarray, y: np.ndarray, d: np.ndarray) -> None:
        """Persist immutable fit-time targets and optional diagnostic covariates."""
        self._fit_data_roles_ = (
            self.data.outcome.name,
            self._treatment_name(),
            tuple(self.data.confounders),
            self.data.user_id_name,
        )
        self._fit_weights_used_ = self.weights is not None
        self._fit_user_id_hash_ = (
            self._hash_index(pd.Index(self.data.user_id))
            if self.data.user_id_name is not None else None
        )
        self._fit_sample_fingerprint_ = self._compute_sample_fingerprint(
            X=X, y=y, d=d, cluster_codes=self.cluster_codes_
        )
        if getattr(self.data, "user_id_name", None):
            self._fit_index_ = pd.Index(
                self.data.user_id.copy(), name=self.data.user_id_name
            )
            self._fit_row_index_ = self.data.df.index.copy()
        else:
            self._fit_index_ = self.data.df.index.copy()
            self._fit_row_index_ = None
        self._y = np.asarray(y, dtype=float).copy()
        self._d = np.asarray(d, dtype=int).copy()
        if self.store_diagnostics:
            self._X = np.asarray(X, dtype=float).copy()
        else:
            self._X = None

    def _resolve_estimation_targets(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return fit-time outcomes and treatments for ATE/ATTE/GATE estimation."""
        if self._y is not None and self._d is not None:
            return self._y, self._d

        # Backward-compatibility fallback for older fitted objects.
        X, y, d, _ = self._check_data()
        self._validate_current_data_matches_fit(X=X, y=y, d=d)
        return y, d

    def _resolve_diagnostic_features(self) -> np.ndarray:
        """Return fit-time confounders for diagnostic-only payloads."""
        if self._X is not None:
            return self._X
        if not getattr(self, "_fit_store_diagnostics_", self.store_diagnostics):
            raise RuntimeError(
                "Confounder diagnostics are unavailable because the model was fitted with "
                "store_diagnostics=False."
            )

        # Backward-compatibility fallback for older fitted objects.
        X, y, d, _ = self._check_data()
        self._validate_current_data_matches_fit(X=X, y=y, d=d)
        return X

    def _resolve_estimation_sample(
        self,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Backward-compatible wrapper exposing cached estimation inputs."""
        y, d = self._resolve_estimation_targets()
        has_fit_features = getattr(
            self, "_fit_store_diagnostics_", self.store_diagnostics
        )
        X = self._resolve_diagnostic_features() if has_fit_features else None
        return X, y, d

    def _get_weights(
        self,
        n: int,
        m_hat_adj: Optional[np.ndarray],
        d: np.ndarray,
        score: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute weights for the IRM score.

        Parameters
        ----------
        n : int
            Number of observations.
        m_hat_adj : Optional[np.ndarray]
            Adjusted propensity scores.
        d : np.ndarray
            Treatment indicators.
        score : Optional[str], default None
            Target estimand. If None, uses self.score.

        Returns
        -------
        w : np.ndarray
            Weights for the outcome terms.
        w_bar : np.ndarray
            Weights for the representer terms.
        """
        return _resolve_irm_weights(
            n=n,
            m_hat_adj=m_hat_adj,
            d=d,
            score=self.score if score is None else score,
            weights=self.weights,
            sample_mask=self.overlap_mask_ if getattr(self, "overlap_n_dropped_", 0) else None,
        )

    def _use_normalized_ipw(
        self, score: Optional[str] = None, *, warn: bool = False
    ) -> bool:
        """Return whether Hájek normalization is active for a given score."""
        return _use_normalized_irm_ipw(
            normalize_ipw=self.normalize_ipw,
            score=self.score if score is None else score,
            warn=warn,
        )

    def _normalize_ipw_terms(
        self,
        d: np.ndarray,
        m_hat: np.ndarray,
        score: Optional[str] = None,
        *,
        warn: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute and optionally normalize IPW terms.

        Parameters
        ----------
        d : np.ndarray
            Treatment indicators.
        m_hat : np.ndarray
            Propensity scores.

        Returns
        -------
        h1 : np.ndarray
            IPW term for treated units (d / m_hat).
        h0 : np.ndarray
            IPW term for control units ((1 - d) / (1 - m_hat)).
        """
        return _normalize_irm_ipw_terms(
            d,
            m_hat,
            normalize_ipw=self.normalize_ipw,
            score=self.score if score is None else score,
            warn=warn,
        )

    def _compute_estimate_components(
        self,
        *,
        y: np.ndarray,
        d: np.ndarray,
        g0_hat: np.ndarray,
        g1_hat: np.ndarray,
        m_hat: np.ndarray,
        score: str,
    ) -> Dict[str, np.ndarray]:
        """Compute reusable per-estimate arrays once."""
        n = len(y)
        u0 = y - g0_hat
        u1 = y - g1_hat
        h1, h0, inv_m, inv_1m = self._compute_ipw_components(
            d=d, m_hat=m_hat, score=score
        )
        w, w_bar = self._get_weights(n, m_hat, d, score=score)
        if score == "ATTE":
            # The treated-arm regression cancels analytically from the ATTE.
            psi_b = (w - w_bar * h0) * u0
        else:
            residual0 = _ipw_residual_signal(w_bar * u0, h0, normalize_ipw=self.normalize_ipw)
            residual1 = _ipw_residual_signal(w_bar * u1, h1, normalize_ipw=self.normalize_ipw)
            psi_b = w * (g1_hat - g0_hat) + residual1 - residual0

        return {
            "u0": u0,
            "u1": u1,
            "h1": h1,
            "h0": h0,
            "inv_m": inv_m,
            "inv_1m": inv_1m,
            "w": w,
            "w_bar": w_bar,
            "psi_a": -w,
            "psi_b": psi_b,
        }

    # --------- API ---------
    def _reset_fit_state(self) -> None:
        """Invalidate old predictions and inference before starting a new fit.

        A failed refit must not pair previous nuisance predictions or standard
        errors with new cluster membership or degrees of freedom. Fixed fold
        assignments are configuration and intentionally survive this reset.
        """
        for name in (
            "g0_hat_", "g1_hat_", "m_hat_", "coef_", "se_", "psi_",
            "psi_a_", "psi_b_", "t_stat_", "pval_", "confint_", "summary_",
            "mu_c_", "se_relative_", "confint_relative_", "_fit_data_roles_",
            "sensitivity_result", "sensitivity_summary", "_estimate_alpha_",
            "_uplift_g0_model_", "_uplift_g1_model_", "_uplift_feature_names_",
            "_uplift_y_is_binary_",
        ):
            self.__dict__.pop(name, None)
        self._X = self._y = self._d = None
        self._fit_index_ = self._fit_row_index_ = None
        self._fit_sample_fingerprint_ = None
        self.folds_ = self._full_sample_folds_ = None
        self.m_hat_raw_ = self.overlap_mask_ = None
        self.overlap_n_dropped_ = self.overlap_n_clipped_ = 0
        self.feature_importance_ = None
        self.cluster_codes_ = None
        self.n_clusters_ = self.n_clusters_fit_ = None
        self._fit_cluster_name_ = None
        self.normalize_ipw_effective_ = bool(self.normalize_ipw)

    def fit(
        self,
        data: CausalData | MultiCausalData | None = None,
        *,
        store_diagnostics: Optional[bool] = None,
    ) -> "IRM":
        """Fit nuisance models via cross-fitting.

        Parameters
        ----------
        data : CausalData or MultiCausalData, optional
            Data container. If omitted, use the data already assigned to the estimator.
        store_diagnostics : Optional[bool], default None
            Optional override for whether the fitted model should retain
            diagnostics-oriented arrays and expose diagnostic payloads from
            subsequent ``estimate()`` calls. Outcome and treatment snapshots are
            always retained to keep post-fit estimation deterministic.

        Returns
        -------
        self : IRM
            Fitted estimator.
        """
        if self._one_hot_model is not None:
            # The next fit may need a binary propensity or a different outcome
            # learner. Drop only automatic defaults, including on a failed refit.
            if self._ml_m_is_default:
                self.ml_m = None
            if self._ml_g_is_default:
                self.ml_g = None
        self._one_hot_model = None
        self._reset_fit_state()
        self.score = "ATE"
        if data is not None:
            self.data = data
        if store_diagnostics is not None:
            self.store_diagnostics = bool(store_diagnostics)
        self._fit_store_diagnostics_ = bool(self.store_diagnostics)
        self.feature_importance_ = None
        if self.data is None:
            raise ValueError(
                "Model must be provided with CausalData either in __init__ or in .fit(data_contracts)."
            )
        if self._uses_one_hot_input():
            self._fit_one_hot()
            return self
        X, y, d, y_is_binary = self._check_data()

        # Initialize default learners if not provided and data is now available
        self._initialize_default_learners_for_fit(y_is_binary=y_is_binary)
        self._ensure_learners_available()
        self._configure_default_learner_parallelism()

        # Cache for sensitivity analysis and effect calculation
        self._validate_fit_config(y_is_binary=y_is_binary)
        self._store_fit_clusters(len(y))
        self._validate_treatment_support(d)
        self._store_fit_sample(X=X, y=y, d=d)

        g0_hat, g1_hat, m_hat, folds, feature_importance = self._cross_fit_nuisances(
            X=X, y=y, d=d, y_is_binary=y_is_binary
        )
        self._store_cross_fitted_predictions(
            g0_hat=g0_hat,
            g1_hat=g1_hat,
            m_hat=m_hat,
            folds=folds,
            feature_importance=feature_importance,
        )

        return self

    def _validate_estimate_request(self, score: str, alpha: float) -> str:
        """Validate estimate() arguments and return normalized score."""
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0,1)")
        score_u = str(score).upper()
        if score_u == "CATE":
            raise NotImplementedError(
                "score='CATE' is a prediction task, not a scalar estimand. "
                "Use model.predict_cate(X) to score new clients."
            )
        if score_u not in {"ATE", "ATTE", "GATE", "GATET"}:
            raise ValueError("score must be 'ATE', 'ATTE', 'GATE', or 'GATET'")
        return score_u

    def _influence_variance(self, influence: np.ndarray) -> float:
        """Variance of a row-averaged influence function, iid or one-way CR1.

        For centered row influences f_i, CR1 is
        G/(G-1) * sum_g (sum_{i in g} f_i)**2 / n**2.
        Cluster sums avoid both row-by-cluster indicators and within-cluster
        outer products. Point estimates remain observation weighted.
        """
        n = len(influence)
        codes = getattr(self, "cluster_codes_", None)
        if codes is None:
            return float(np.var(influence, ddof=1)) / n if n > 1 else 0.0
        if len(codes) != n:
            raise RuntimeError("Cluster membership does not match the estimation sample.")
        G = self.n_clusters_
        if G is None or G < 2:
            raise ValueError("Cluster inference requires at least two retained clusters.")
        sums = np.bincount(codes, weights=influence, minlength=G)
        return float((G / (G - 1)) * np.dot(sums, sums) / (n * n))

    def _inference_reference(self):
        """Use t(G-1) for clusters and preserve normal inference otherwise."""
        if getattr(self, "cluster_codes_", None) is not None:
            return student_t(df=self.n_clusters_ - 1)
        return norm

    def _inference_metadata(self) -> Dict[str, Any]:
        clustered = getattr(self, "cluster_codes_", None) is not None
        return {
            "cov_type": "cluster" if clustered else "iid",
            "cluster_name": getattr(self, "_fit_cluster_name_", None),
            "n_clusters_fit": getattr(self, "n_clusters_fit_", None),
            "n_clusters": getattr(self, "n_clusters_", None),
            "covariance_correction": (
                self.n_clusters_ / (self.n_clusters_ - 1) if clustered else None
            ),
            "inference_distribution": "t" if clustered else "normal",
            "inference_df": self.n_clusters_ - 1 if clustered else None,
        }

    def _solve_moment_equation(
        self,
        *,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
        alpha: float,
    ) -> Tuple[float, np.ndarray, float, float, float, float, float, float]:
        """Solve the moment equation and compute inference statistics."""
        n = len(psi_a)
        # Jacobian (Neyman score derivative) for the one-dimensional moment.
        J = float(np.mean(psi_a))

        if abs(J) < 1e-16:
            theta_hat = np.nan
            IF = np.zeros(n)
            se = np.nan
        else:
            # Closed-form root of E_n[psi_a * theta + psi_b] = 0.
            theta_hat = -float(np.mean(psi_b) / J)
            psi_res = psi_b + psi_a * theta_hat
            # Estimated influence function and its plug-in sandwich variance.
            IF = -psi_res / J
            var = self._influence_variance(IF)
            se = float(np.sqrt(max(var, 0.0)))

        if se > 0:
            t_stat = theta_hat / se
        elif se == 0 and np.isfinite(theta_hat) and theta_hat != 0:
            t_stat = np.copysign(np.inf, theta_hat)
        else:
            t_stat = np.nan
        reference = self._inference_reference()
        pval = 2 * reference.sf(abs(t_stat))
        z = reference.ppf(1 - alpha / 2.0)
        ci_low = theta_hat - z * se
        ci_high = theta_hat + z * se

        return theta_hat, IF, se, t_stat, pval, ci_low, ci_high, z

    def _cache_estimate_core(
        self,
        *,
        theta_hat: float,
        se: float,
        IF: np.ndarray,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
    ) -> None:
        """Cache core estimate quantities used by diagnostics/sensitivity."""
        self.coef_ = np.array([theta_hat])
        self.se_ = np.array([se])
        self.psi_ = IF
        self.psi_a_ = psi_a
        self.psi_b_ = psi_b

    def _compute_relative_effect_stats(
        self,
        *,
        theta_hat: float,
        IF: np.ndarray,
        w: np.ndarray,
        w_bar: np.ndarray,
        g0_hat: np.ndarray,
        u0: np.ndarray,
        h0: np.ndarray,
        z: float,
        score: Optional[str] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Compute relative effect and delta-method interval."""
        # Orthogonal signal for baseline E[w * Y(0)].
        psi_mu_c = w * g0_hat + _ipw_residual_signal(
            w_bar * u0, h0, normalize_ipw=self._use_normalized_ipw(score=score),
        )

        mu_c = float(np.mean(psi_mu_c))
        IF_mu = psi_mu_c - w * mu_c
        mu_c_var = self._influence_variance(IF_mu)
        mu_c_se = float(np.sqrt(max(mu_c_var, 0.0)))
        tau_rel = np.nan
        ci_low_rel = np.nan
        ci_high_rel = np.nan
        se_rel = np.nan

        baseline_too_small = mu_c == 0.0 or abs(mu_c) < self.relative_baseline_min
        baseline_low_signal = (
            np.isfinite(mu_c_se) and mu_c_se > 0.0 and abs(mu_c) <= z * mu_c_se
        )

        if np.isfinite(mu_c) and not (baseline_too_small or baseline_low_signal):
            ratio = theta_hat / mu_c
            tau_rel = ratio * 100.0
            with np.errstate(divide="ignore", invalid="ignore"):
                # Delta-method IF for tau_rel = 100 * theta / mu_c.
                IF_rel = ((IF - ratio * IF_mu) / mu_c) * 100.0
            var_rel = self._influence_variance(IF_rel)
            se_rel = float(np.sqrt(max(var_rel, 0.0)))
            ci_low_rel = tau_rel - z * se_rel
            ci_high_rel = tau_rel + z * se_rel
            if ci_low_rel > ci_high_rel:
                ci_low_rel, ci_high_rel = ci_high_rel, ci_low_rel
        else:
            reasons = []
            if not np.isfinite(mu_c):
                reasons.append("is not finite")
            if baseline_too_small:
                reasons.append(
                    f"is zero or below relative_baseline_min={self.relative_baseline_min:.3e}"
                )
            if baseline_low_signal:
                reasons.append(f"is within {z:.2f} SE of 0 (SE={mu_c_se:.3e})")
            reason_str = "; ".join(reasons) if reasons else "is too small"
            warnings.warn(
                f"Relative effect baseline |mu_c|={abs(mu_c):.3e} {reason_str}. "
                "Relative estimates are set to NaN.",
                RuntimeWarning,
            )

        return mu_c, tau_rel, ci_low_rel, ci_high_rel, se_rel

    def _build_estimate_diagnostic_data(
        self,
        *,
        y: np.ndarray,
        d: np.ndarray,
        g0_hat: np.ndarray,
        g1_hat: np.ndarray,
        m_hat: np.ndarray,
        w: np.ndarray,
        w_bar: np.ndarray,
        IF: np.ndarray,
        psi_b: np.ndarray,
        score: str,
        normalize_ipw_effective: bool,
        x: Optional[np.ndarray],
        inv_m: np.ndarray,
        inv_1m: np.ndarray,
    ) -> Optional[Any]:
        """Build optional diagnostics payload for CausalEstimate."""
        return _build_irm_estimate_diagnostic_data(
            model=self,
            y=y,
            d=d,
            g0_hat=g0_hat,
            g1_hat=g1_hat,
            m_hat=m_hat,
            w=w,
            w_bar=w_bar,
            IF=IF,
            psi_b=psi_b,
            score=score,
            normalize_ipw_effective=normalize_ipw_effective,
            x=x,
            inv_m=inv_m,
            inv_1m=inv_1m,
        )

    def _build_causal_estimate(
        self,
        *,
        score: str,
        alpha: float,
        theta_hat: float,
        se: float,
        t_stat: float,
        pval: float,
        ci_low: float,
        ci_high: float,
        tau_rel: float,
        ci_low_rel: float,
        ci_high_rel: float,
        y: np.ndarray,
        d: np.ndarray,
        normalize_ipw_effective: bool,
        diag: Optional[UnconfoundednessDiagnosticData],
    ) -> CausalEstimate:
        """Build the CausalEstimate object."""
        treatment_mean = float(np.mean(y[d == 1])) if np.any(d == 1) else np.nan
        control_mean = float(np.mean(y[d == 0])) if np.any(d == 0) else np.nan

        return CausalEstimate(
            estimand=score,
            model="IRM",
            model_options={
                "n_folds": self.n_folds,
                "n_rep": self.n_rep,
                "normalize_ipw": normalize_ipw_effective,
                "overlap_policy": self.overlap_policy,
                "overlap_threshold": self.overlap_threshold,
                "overlap_n_dropped": int(getattr(self, "overlap_n_dropped_", 0)),
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "std_error": se,
                "std_error_relative": float(self.se_relative_[0]),
                "t_stat": t_stat,
                **self._inference_metadata(),
                "se_approx_hajek": False,
                "se_approx_weight_norm": False,
                "uses_custom_weights": self.weights is not None,
            },
            value=theta_hat,
            ci_upper_absolute=ci_high,
            ci_lower_absolute=ci_low,
            value_relative=tau_rel,
            ci_upper_relative=ci_high_rel,
            ci_lower_relative=ci_low_rel,
            alpha=alpha,
            p_value=pval,
            is_significant=bool(pval < alpha) if np.isfinite(pval) else False,
            n_treated=int(np.sum(d == 1)),
            n_control=int(np.sum(d == 0)),
            treatment_mean=treatment_mean,
            control_mean=control_mean,
            outcome=self.data.outcome.name,
            treatment=self._treatment_name(),
            confounders=list(self.data.confounders),
            time=datetime.now().strftime("%Y-%m-%d"),
            diagnostic_data=diag,
        )

    def _update_estimate_state(
        self,
        *,
        theta_hat: float,
        se: float,
        t_stat: float,
        pval: float,
        ci_low: float,
        ci_high: float,
        results: CausalEstimate,
    ) -> None:
        """Finalize and cache estimate state used by public accessors."""
        self.coef_ = np.array([theta_hat])
        self.se_ = np.array([se])
        self.t_stat_ = np.array([t_stat])
        self.pval_ = np.array([pval])
        self.confint_ = np.array([[ci_low, ci_high]])
        self._estimate_alpha_ = results.alpha
        self.summary_ = results.summary()
        self.__dict__.pop("sensitivity_result", None)
        self.__dict__.pop("sensitivity_summary", None)

    def estimate(
        self,
        score: str = "ATE",
        alpha: float = 0.05,
        groups: pd.DataFrame | pd.Series | np.ndarray | None = None,
        cov_type: str = "HC3",
        cov_kwds: Optional[Dict[str, Any]] = None,
        *,
        diagnostic_data: bool = True,
    ) -> CausalEstimate | MultiCausalEstimate | GateEstimate | MultiGateEstimate:
        """Compute treatment effects using stored nuisance predictions.

        Parameters
        ----------
        score : {"ATE", "ATTE", "GATE", "GATET"}, default "ATE"
            Target estimand.
        alpha : float, default 0.05
            Significance level for intervals.
        groups : pd.DataFrame, pd.Series or np.ndarray, optional
            Group labels or indicator columns for ``score="GATE"`` or
            ``score="GATET"``. Scalar binary treatment can use
            ``self.data.gate_groups`` when this argument is omitted. For one-hot
            subgroup estimation, supply ``groups`` explicitly.
            Subgroup estimation requires a ``user_id`` column at fit time.
            Pandas inputs align to those observation IDs. The original row
            index is also accepted when its mapping to observation IDs is
            unchanged. One-dimensional NumPy arrays follow the row order of
            the retained fit sample.
        cov_type : {"HC0", "HC1", "HC2", "HC3"}, default "HC3"
            Robust covariance type for ``score="GATE"`` / ``score="GATET"`` inference.
            ATE/ATTE inference instead follows the fit-time clustering configuration.
        cov_kwds : Optional[Dict[str, Any]], default None
            Ignored for scalar binary subgroup inference. For one-hot subgroup
            inference, configure covariance through ``cov_type`` and omit
            ``cov_kwds``.
        diagnostic_data : bool, default True
            Attach diagnostics when the estimator was fitted with
            ``store_diagnostics=True``.

        Returns
        -------
        CausalEstimate, MultiCausalEstimate, GateEstimate or MultiGateEstimate
            ATE and ATTE return a ``CausalEstimate`` for scalar binary treatment
            or a ``MultiCausalEstimate`` with one contrast per active arm for
            one-hot treatment, including a two-column encoding. GATE and GATET
            return a ``GateEstimate`` for scalar binary treatment or a
            ``MultiGateEstimate`` with effects for each subgroup and active arm.
            A ``GateEstimate`` supports subgroup-versus-zero inference in
            ``summary()`` and group comparisons in ``contrast(...)`` and
            ``pairwise_summary(...)``. Use ``for_treatment(name)`` to extract a
            ``GateEstimate`` from a ``MultiGateEstimate``.
        """
        backend = self._one_hot_model
        if backend is not None:
            if cov_kwds and str(score).upper() in {"GATE", "GATET"}:
                raise ValueError("One-hot subgroup covariance supports cov_type only; omit cov_kwds.")
            backend.normalize_ipw = self.normalize_ipw
            backend.relative_baseline_min = self.relative_baseline_min
            result = backend.estimate(
                score=score, alpha=alpha, diagnostic_data=diagnostic_data and self.store_diagnostics,
                groups=groups, cov_type=cov_type,
            )
            result.model_options.update(overlap_policy="clip", overlap_threshold=backend.trimming_threshold)
            return result
        check_is_fitted(self, attributes=["g0_hat_", "g1_hat_", "m_hat_"])
        score = self._validate_estimate_request(score=score, alpha=alpha)
        self.score = score

        if score in {"GATE", "GATET"}:
            subgroup_estimator = (
                estimate_gate_from_irm if score == "GATE" else estimate_gatet_from_irm
            )
            return subgroup_estimator(
                irm_model=self,
                groups=groups,
                alpha=alpha,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                diagnostic_data=diagnostic_data,
            )

        # For ATTE we intentionally disable Hájek even if normalize_ipw=True.
        normalize_ipw_effective = self._use_normalized_ipw(score=score, warn=False)
        self.normalize_ipw_effective_ = normalize_ipw_effective
        y, d = self._resolve_estimation_targets()
        g0_hat, g1_hat, m_hat = self.g0_hat_, self.g1_hat_, self.m_hat_

        components = self._compute_estimate_components(
            y=y, d=d, g0_hat=g0_hat, g1_hat=g1_hat, m_hat=m_hat, score=score
        )
        w = components["w"]
        w_bar = components["w_bar"]
        psi_a = components["psi_a"]
        psi_b = components["psi_b"]
        theta_hat, IF, se, t_stat, pval, ci_low, ci_high, z = (
            self._solve_moment_equation(psi_a=psi_a, psi_b=psi_b, alpha=alpha)
        )
        self._cache_estimate_core(
            theta_hat=theta_hat, se=se, IF=IF, psi_a=psi_a, psi_b=psi_b
        )

        mu_c, tau_rel, ci_low_rel, ci_high_rel, se_rel = (
            self._compute_relative_effect_stats(
                theta_hat=theta_hat,
                IF=IF,
                w=w,
                w_bar=w_bar,
                g0_hat=g0_hat,
                u0=components["u0"],
                h0=components["h0"],
                z=z,
                score=score,
            )
        )
        self.mu_c_ = mu_c
        self.se_relative_ = np.array([se_rel])
        self.confint_relative_ = np.array([[ci_low_rel, ci_high_rel]])

        diag = None
        if diagnostic_data and self.store_diagnostics:
            diag = self._build_estimate_diagnostic_data(
                y=y,
                d=d,
                g0_hat=g0_hat,
                g1_hat=g1_hat,
                m_hat=m_hat,
                w=w,
                w_bar=w_bar,
                IF=IF,
                psi_b=psi_b,
                score=score,
                normalize_ipw_effective=normalize_ipw_effective,
                x=self._resolve_diagnostic_features(),
                inv_m=components["inv_m"],
                inv_1m=components["inv_1m"],
            )

        results = self._build_causal_estimate(
            score=score,
            alpha=alpha,
            theta_hat=theta_hat,
            se=se,
            t_stat=t_stat,
            pval=pval,
            ci_low=ci_low,
            ci_high=ci_high,
            tau_rel=tau_rel,
            ci_low_rel=ci_low_rel,
            ci_high_rel=ci_high_rel,
            y=y,
            d=d,
            normalize_ipw_effective=normalize_ipw_effective,
            diag=diag,
        )
        self._update_estimate_state(
            theta_hat=theta_hat,
            se=se,
            t_stat=t_stat,
            pval=pval,
            ci_low=ci_low,
            ci_high=ci_high,
            results=results,
        )

        return results

    @property
    def diagnostics_(self) -> Dict[str, Any]:
        """Return fitted nuisance predictions and available diagnostics.

        ``m_hat`` contains the effective propensities. Scalar binary treatment
        exposes ``g0_hat`` and ``g1_hat`` as vectors, with overlap settings,
        the overlap mask, and cluster metadata. One-hot treatment exposes
        ``g_hat`` and ``m_hat`` as matrices with one column per fitted arm.
        In either mode, ``m_hat_raw``, ``folds``, and ``feature_importance``
        are ``None`` when fitted with ``store_diagnostics=False``.
        """
        backend = self._one_hot_model
        if backend is not None:
            return backend.diagnostics_
        check_is_fitted(self, attributes=["m_hat_", "g0_hat_", "g1_hat_"])
        return {
            "m_hat": self.m_hat_,
            "m_hat_raw": getattr(self, "m_hat_raw_", None),
            "overlap_policy": self.overlap_policy,
            "overlap_threshold": self.overlap_threshold,
            "overlap_mask": getattr(self, "overlap_mask_", None),
            "g0_hat": self.g0_hat_,
            "g1_hat": self.g1_hat_,
            "folds": getattr(self, "folds_", None),
            "feature_importance": getattr(self, "feature_importance_", None),
            "cluster_codes": getattr(self, "cluster_codes_", None),
            "cluster_name": getattr(self, "_fit_cluster_name_", None),
        }

    def gate(
        self,
        groups: pd.DataFrame | pd.Series | np.ndarray,
        alpha: float = 0.05,
        cov_type: str = "HC3",
        cov_kwds: Optional[Dict[str, Any]] = None,
        *,
        diagnostic_data: bool = True,
    ) -> GateEstimate | MultiGateEstimate:
        """Convenience wrapper for ``estimate(score="GATE", ...)``.

        Parameters
        ----------
        groups : pd.DataFrame, pd.Series or np.ndarray
            Subgroup labels or a strict dummy basis. See ``estimate()`` for
            alignment to fit-time observation IDs.
        alpha : float, default 0.05
            Significance level for confidence intervals.
        cov_type : {"HC0", "HC1", "HC2", "HC3"}, default "HC3"
            Robust covariance type for subgroup inference.
        cov_kwds : Optional[Dict[str, Any]], default None
            Ignored for scalar binary subgroup inference. Omit for one-hot treatment.
        diagnostic_data : bool, default True
            Attach diagnostics when the estimator was fitted with
            ``store_diagnostics=True``.

        Returns
        -------
        GateEstimate or MultiGateEstimate
            Estimated subgroup effects and optional diagnostics. With one-hot
            treatment, ``for_treatment(name)`` extracts the subgroup estimates
            for one active arm versus control.
        """
        return self.estimate(
            score="GATE",
            groups=groups,
            alpha=alpha,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            diagnostic_data=diagnostic_data,
        )

    def gatet(
        self,
        groups: pd.DataFrame | pd.Series | np.ndarray,
        alpha: float = 0.05,
        cov_type: str = "HC3",
        cov_kwds: Optional[Dict[str, Any]] = None,
        *,
        diagnostic_data: bool = True,
    ) -> GateEstimate | MultiGateEstimate:
        """Estimate subgroup effects for treated recipients via ``estimate()``.

        The arguments follow ``gate()``. With one-hot treatment, each group's
        contrast for an active arm targets that arm's recipients.
        """
        return self.estimate(
            score="GATET",
            groups=groups,
            alpha=alpha,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            diagnostic_data=diagnostic_data,
        )

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE for scalar binary treatment using full-sample scoring models."""
        if self._one_hot_model is not None:
            raise ValueError("predict_cate requires a scalar binary treatment.")
        from causalis.scenarios.uplift.model import predict_cate

        return predict_cate(self, X)

    # --------- Sensitivity ---------
    def _sensitivity_element_est(
        self,
        y: Optional[np.ndarray] = None,
        d: Optional[np.ndarray] = None,
        g0: Optional[np.ndarray] = None,
        g1: Optional[np.ndarray] = None,
        m_hat: Optional[np.ndarray] = None,
        w: Optional[np.ndarray] = None,
        w_bar: Optional[np.ndarray] = None,
        psi: Optional[np.ndarray] = None,
        inv_m: Optional[np.ndarray] = None,
        inv_1m: Optional[np.ndarray] = None,
        *,
        g_hat: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute elements needed for sensitivity bias bounds.

        Mirrors a standard IRM sensitivity element computation using fitted nuisances.
        Requires fit() to have been called.

        Parameters
        ----------
        y : Optional[np.ndarray], default None
            Outcomes. If None, uses cached outcomes.
        d : Optional[np.ndarray], default None
            Treatment indicators. If None, uses cached indicators.
        g0 : Optional[np.ndarray], default None
            Outcome predictions under control. If None, uses fitted g0_hat_.
        g1 : Optional[np.ndarray], default None
            Outcome predictions under treatment. If None, uses fitted g1_hat_.
        m_hat : Optional[np.ndarray], default None
            Propensity scores. If None, uses fitted m_hat_.
        w : Optional[np.ndarray], default None
            Outcome weights. If None, computed internally.
        w_bar : Optional[np.ndarray], default None
            Representer weights. If None, computed internally.
        psi : Optional[np.ndarray], default None
            Score values. If None, uses fitted psi_.

        Returns
        -------
        dict
            Sensitivity elements including 'sigma2', 'nu2', 'psi_sigma2', 'psi_nu2',
            'riesz_rep', 'm_alpha', and 'psi'.
        """
        if self._one_hot_model is not None:
            if any(value is not None for value in (g0, g1, w, w_bar, inv_m, inv_1m)):
                raise ValueError("One-hot sensitivity uses the arm-specific g_hat and m_hat matrices.")
            return self._one_hot_model._sensitivity_element_est(y=y, d=d, g_hat=g_hat, m_hat=m_hat, psi=psi)
        if g_hat is not None:
            raise ValueError("Binary sensitivity uses g0 and g1 for the two outcome regressions.")
        if any(
            getattr(self, attr) is None for attr in ["g0_hat_", "g1_hat_", "m_hat_"]
        ):
            raise RuntimeError("IRM model must be fitted before sensitivity analysis.")

        if y is None:
            y = self._y
        if d is None:
            d = self._d

        if y is None or d is None:
            # Backward-compatibility fallback for older fitted objects.
            X_cur, y_cur, d_cur, _ = self._check_data()
            self._validate_current_data_matches_fit(X=X_cur, y=y_cur, d=d_cur)
            if y is None:
                y = y_cur
            if d is None:
                d = d_cur

        if m_hat is None:
            m_hat = np.asarray(self.m_hat_, dtype=float)
        if g0 is None:
            g0 = np.asarray(self.g0_hat_, dtype=float)
        if g1 is None:
            g1 = np.asarray(self.g1_hat_, dtype=float)

        from causalis.scenarios.unconfoundedness._sensitivity_inputs import (
            compute_irm_sensitivity_elements,
        )

        return compute_irm_sensitivity_elements(
            model=self,
            y=np.asarray(y, dtype=float),
            d=np.asarray(d, dtype=int),
            g0=np.asarray(g0, dtype=float),
            g1=np.asarray(g1, dtype=float),
            m_hat=np.asarray(m_hat, dtype=float),
            w=w,
            w_bar=w_bar,
            psi=psi,
            inv_m=inv_m,
            inv_1m=inv_1m,
            score=getattr(self, "score", "ATE"),
        )

    def sensitivity_analysis(
        self,
        cf_y: Optional[float] = None,
        cf_d: Optional[float] = None,
        rho: float = 1.0,
        H0: float = 0.0,
        alpha: float = 0.05,
        *,
        r2_y: Optional[float] = None,
        r2_d: Optional[float] = None,
    ) -> "IRM":
        """Compute and cache sensitivity to unobserved confounding after ATE or ATTE estimation.

        Supply both strengths for scalar binary treatment, either by their
        current names or deprecated aliases. With one-hot treatment, omitted
        strengths default to zero.

        Parameters
        ----------
        cf_y : float, optional
            Outcome strength, R^2_{Y-g_s ~ g-g_s}, in [0, 1).
        cf_d : float or np.ndarray, optional
            Treatment strength via the Riesz representer in [0, 1). For one-hot
            treatment, a scalar applies to all contrasts. An array supplies one
            strength per active arm in fitted order.
        rho : float or np.ndarray, default 1.0
            Correlation between unobserved components in [-1, 1]. For one-hot
            treatment, a scalar applies to all contrasts and an array supplies
            one correlation per active arm in fitted order.
        H0 : float, default 0.0
            Null hypothesis for robustness values.
        alpha : float, default 0.05
            Two-sided significance level for the confidence bounds.
        r2_y : float, optional
            Deprecated alias for ``cf_y``.
        r2_d : float or np.ndarray, optional
            Deprecated alias for ``cf_d``.

        Returns
        -------
        IRM
            The estimator with its sensitivity result cached.
        """
        backend = self._one_hot_model
        if backend is not None:
            backend.sensitivity_analysis(cf_y=cf_y, cf_d=cf_d, rho=rho, H0=H0, alpha=alpha,
                                         r2_y=r2_y, r2_d=r2_d)
            return self
        from causalis.scenarios.unconfoundedness.refutation.unconfoundedness.sensitivity import (
            sensitivity_analysis as sa_fn,
        )

        check_is_fitted(self, attributes=["coef_", "se_", "psi_"])

        sa_fn(self, cf_y=cf_y, cf_d=cf_d, r2_y=r2_y, r2_d=r2_d, rho=rho, H0=H0, alpha=alpha)

        return self

    def confint(self, alpha: float | None = None) -> pd.DataFrame:
        """Return pointwise confidence intervals after ATE or ATTE estimation.

        Parameters
        ----------
        alpha : float, optional
            Two-sided significance level. If omitted, scalar binary treatment
            uses 0.05 and one-hot treatment uses the latest ATE or ATTE
            estimate's level.

        Returns
        -------
        pd.DataFrame
            An interval for scalar binary treatment, or one interval per active
            arm versus control for one-hot treatment.
        """
        backend = self._one_hot_model
        if backend is not None:
            return backend.confint(alpha=alpha)
        if alpha is None:
            alpha = 0.05
        check_is_fitted(self, attributes=["coef_", "se_"])
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0,1)")
        z = self._inference_reference().ppf(1 - alpha / 2.0)
        ci_low = self.coef_[0] - z * self.se_[0]
        ci_high = self.coef_[0] + z * self.se_[0]
        return pd.DataFrame(
            {f"{alpha/2*100:.1f} %": [ci_low], f"{(1-alpha/2)*100:.1f} %": [ci_high]},
            index=[self._treatment_name()],
        )

    def __repr__(self) -> str:
        """Concise representation of IRM to avoid verbose learner output."""
        status = "fitted" if self.__sklearn_is_fitted__() else "unfitted"
        return f"IRM(status='{status}', n_folds={self.n_folds}, random_state={self.random_state})"

    _repr_html_ = None
    _repr_mimebundle_ = None
