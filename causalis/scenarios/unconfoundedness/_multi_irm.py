from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone, BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted
from scipy.stats import norm
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

from causalis.data_contracts import CausalData, MultiCausalData
from causalis.data_contracts.multicausal_estimate import MultiCausalEstimate
from causalis.data_contracts.multi_gate_estimate import MultiGateEstimate
from causalis.data_contracts.causal_diagnostic_data import MultiUnconfoundednessDiagnosticData
from ._irm_results import _IRMResultsMixin
from ._score_utils import _ipw_residual_signal
from ._utils import _predict_outcome_mean
from ._feature_importance import _extract_native_feature_importance, _summarize_fold_feature_importances
from ._multi_utils import (
    _is_binary,
    _normalize_multiclass_ipw_terms,
    _predict_propensity_matrix,
    _safe_is_classifier,
    _trim_multiclass_propensity,
)


class MultiTreatmentIRM(_IRMResultsMixin, BaseEstimator):
    r"""Interactive Regression Model (IRM) for multi-treatment unconfoundedness.

    DoubleML-style cross-fitting estimator consuming a one-hot data contract and
    producing pairwise contrasts between each active treatment arm and the
    baseline arm (column 0). The model supports ``K >= 2`` mutually exclusive
    treatment arms encoded as one-hot columns.

    Parameters
    ----------
    data : CausalData or MultiCausalData, optional
        Data container with outcome, one-hot treatment indicators, and confounders.
        May be supplied to ``fit()``. The declared control must be the first
        treatment column. Clustered inference is unavailable for one-hot data.
    ml_g : estimator, optional
        Learner for :math:`\mathbb{E}[Y \mid X, D=k]`. Regressors use
        ``predict()``. Probabilistic classifiers average numeric outcome
        classes using ``predict_proba()``. Defaults to a CatBoost classifier
        for binary outcomes or a CatBoost regressor otherwise, when available.
    ml_m : classifier, optional
        Learner for the generalized propensity score
        :math:`\mathbb{P}(D=k \mid X)`. Must support ``predict_proba()``.
        Defaults to a CatBoost classifier when available.
    n_folds : int, default 5
        Number of cross-fitting folds.
    n_rep : int, default 1
        Number of repetitions of sample splitting. Currently only 1 is supported.
    normalize_ipw : bool, default False
        Whether to normalize inverse-probability terms within the score. Applied
        to ``score="ATE"`` only. For ``score="ATTE"``, normalization is ignored
        to preserve the canonical orthogonal ATTE score used by the estimator.
    trimming_rule : {"truncate"}, default "truncate"
        Trimming approach for propensity scores.
    trimming_threshold : float, default 1e-2
        Lower bound on each component of the projected propensity vector.
    random_state : Optional[int], default None
        Random seed for fold creation.
    n_jobs : int, default 1
        Number of parallel jobs for fold-level cross-fitting.
        Use `-1` to use all available CPUs.
        Practical guidance:
        - Start with `n_jobs=1` for stable, low-contention defaults.
        - Increase to `n_jobs=2/4/-1` when cross-fitting is the bottleneck.
        - If nuisance learners are already multithreaded (e.g. CatBoost with
          ``thread_count=-1``), keep `n_jobs=1` or set learner threads to `1`
          to avoid CPU oversubscription.
    store_diagnostics : bool, default True
        Whether to retain raw fit-time arrays and diagnostic-only artifacts on
        the fitted model. With ``False``, the fit omits diagnostic copies of
        confounders, raw propensities, and feature importance summaries. The
        ``folds`` field in ``diagnostics_`` is then ``None``. The original
        split is retained internally for sensitivity benchmark refits.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> from causalis.dgp.multicausaldata import generate_multi_dml_cx_26
    >>> from causalis.scenarios.multi_unconfoundedness.model import MultiTreatmentIRM
    >>> data = generate_multi_dml_cx_26(
    ...     n=1000,
    ...     seed=3141,
    ...     return_causal_data=True,
    ... )
    >>> irm = MultiTreatmentIRM(
    ...     data=data,
    ...     ml_g=LinearRegression(),
    ...     ml_m=make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    ...     n_folds=3,
    ...     random_state=3141,
    ... )
    >>> res_ate = irm.fit().estimate(score="ATE")
    >>> res_ate.summary()  # doctest: +SKIP
    >>> res_atte = irm.estimate(score="ATTE")
    >>> res_atte.value  # doctest: +SKIP

    Notes
    -----
    Let :math:`W = (Y, D, X)` where :math:`D \in \{0, 1, \dots, K-1\}` and arm
    :math:`0` is the designated baseline. Define the arm-specific outcome
    regressions and generalized propensity scores as

    .. math::

        g_{0, k}(x) = \mathbb{E}[Y \mid D=k, X=x], \qquad
        m_{0, k}(x) = \mathbb{P}(D=k \mid X=x).

    Under multi-arm unconfoundedness and overlap,

    .. math::

        (Y(0), \dots, Y(K-1)) \perp D \mid X,
        \qquad
        0 < m_{0, k}(X) < 1 \ \text{a.s. for all } k,

    the pairwise baseline ATE for arm :math:`k > 0` is

    .. math::

        \theta_{0, k}^{ATE}
        =
        \mathbb{E}[g_{0, k}(X) - g_{0, 0}(X)].

    The corresponding pairwise ATTE conditions on membership in arm :math:`k`:

    .. math::

        \theta_{0, k}^{ATTE}
        =
        \mathbb{E}[g_{0, k}(X) - g_{0, 0}(X) \mid D=k].

    This implementation cross-fits all arm-specific outcome nuisances
    :math:`\hat g_k(X)` and all class propensities :math:`\hat m_k(X)`. The
    propensity vector is projected onto the simplex with this lower bound on
    each component so that every row sums to one.

    Estimation solves the sample moment equation

    .. math::

        \mathbb{E}_n[\psi_{a, k}(W_i; \hat\eta)\theta_k + \psi_{b, k}(W_i; \hat\eta)] = 0,

    which yields the closed-form estimate

    .. math::

        \hat\theta_k
        =
        -\frac{\mathbb{E}_n[\psi_{b, k}(W_i; \hat\eta)]}
        {\mathbb{E}_n[\psi_{a, k}(W_i; \hat\eta)]}.

    For the pairwise ATE, the score component for each active arm :math:`k > 0`
    is

    .. math::

        \psi_{b, k}^{ATE}
        =
        \hat g_k(X) - \hat g_0(X)
        +
        (Y - \hat g_k(X)) \frac{d_k}{\tilde m_k(X)}
        -
        (Y - \hat g_0(X)) \frac{d_0}{\tilde m_0(X)},

    with :math:`\psi_{a, k} = -1`. Here :math:`d_k = 1\{D=k\}` and
    :math:`\tilde m_k` denotes the projected propensity for arm :math:`k`.
    With Hájek normalization the influence function also accounts for the
    estimated mean inverse-probability weight in each treatment arm.

    For the pairwise ATTE, let :math:`p_k = \mathbb{E}[d_k]`. Because
    :math:`Y(k)` is observed for treated units in arm :math:`k`, the orthogonal
    (doubly robust) score takes the baseline-regression form

    .. math::

        \psi_{b, k}^{ATTE}
        =
        \frac{d_k}{p_k} (Y - \hat g_0(X))
        -
        \frac{d_0}{p_k}
        \frac{\tilde m_k(X)}{\tilde m_0(X)}
        (Y - \hat g_0(X)).

    For ATTE, :math:`\psi_{a, k} = -d_k / p_k`. This coefficient accounts for
    variability in the estimated treatment share in Wald inference.
    """
    _model_name = "MultiTreatmentIRM"
    relative_baseline_min = 0.0

    def __init__(
        self,
        data: Optional[CausalData | MultiCausalData] = None,
        ml_g: Any = None,
        ml_m: Any = None,
        *,
        n_folds: int = 5,
        n_rep: int = 1,
        normalize_ipw: bool = False,
        trimming_rule: str = "truncate",
        trimming_threshold: float = 1e-2,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        store_diagnostics: bool = True,
    ) -> None:
        self.data = data
        self.ml_g = ml_g
        self.ml_m = ml_m
        self._ml_g_is_default = False
        self._ml_m_is_default = False
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.score = "ATE"
        self.normalize_ipw = bool(normalize_ipw)
        self.trimming_rule = str(trimming_rule)
        self.trimming_threshold = float(trimming_threshold)
        self.random_state = random_state
        self.n_jobs = int(n_jobs)
        self.store_diagnostics = bool(store_diagnostics)
        self.normalize_ipw_effective_ = bool(normalize_ipw)
        self._X = None
        self._y = None
        self._d = None
        self._fit_store_diagnostics_ = bool(store_diagnostics)
        self._fit_sample_fingerprint_ = None
        self.folds_ = None
        self.m_hat_raw_ = None
        if not np.isfinite(self.trimming_threshold) or not (0.0 <= self.trimming_threshold < 0.5):
            raise ValueError("trimming_threshold must be finite and in [0, 0.5).")
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer.")

        # Initialize default learners if not provided
        if HAS_CATBOOST:
            if self.ml_m is None:
                self.ml_m = CatBoostClassifier(
                    loss_function="MultiClass",
                    thread_count=-1,
                    logging_level='Silent',
                    allow_writing_files=False,
                    random_seed=self.random_state,
                )
                self._ml_m_is_default = True
            if self.ml_g is None and self.data is not None:
                y_is_binary = False
                try:
                    y_tmp = self.data.df[self.data.outcome_name].to_numpy(copy=False)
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
                    self._ml_g_is_default = True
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

    def _check_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
        """Validate input contract and return model-ready arrays."""
        if not isinstance(self.data, (CausalData, MultiCausalData)):
            raise TypeError(
                f"data must be one-hot CausalData or MultiCausalData, got {type(self.data).__name__}."
            )
        names = self.data.treatment_names
        if len(names) < 2:
            raise ValueError("Need at least 2 treatment columns (baseline + at least one active treatment).")
        if names[0] != self.data.control_treatment or len(set(names)) != len(names):
            raise ValueError("One-hot treatment names must be distinct and start with the declared control.")
        if getattr(self.data, "cluster_name", None) is not None:
            raise NotImplementedError("Clustered inference is not implemented for one-hot treatment arms.")

        df = self.data.df
        d = np.empty((len(df), len(names)), dtype=np.int8)
        for k, name in enumerate(names):
            values = df[name].to_numpy(copy=False)
            if values.ndim != 1 or not np.all((values == 0) | (values == 1)):
                raise ValueError("Treatment matrix must be one-hot encoded with 0/1 entries.")
            d[:, k] = values
        if not np.all(d.sum(axis=1) == 1):
            raise ValueError("Treatment matrix must be one-hot encoded with exactly one active treatment per row.")

        x_cols = self.data.confounders
        if not x_cols:
            raise ValueError("One-hot treatment data must include non-empty confounders.")
        X = np.empty((len(df), len(x_cols)), dtype=float, order="F")
        for j, name in enumerate(x_cols):
            X[:, j] = df[name].to_numpy(dtype=float, copy=False)
        y = df[self.data.outcome_name].to_numpy(dtype=float, copy=True)
        y_is_binary = _is_binary(y)

        return X, y, d, y_is_binary, len(names)

    def _use_normalized_ipw(self, score: Optional[str] = None) -> bool:
        """Return whether Hajek-style IPW normalization is active for a score."""
        score_u = str(self.score if score is None else score).upper()
        return bool(self.normalize_ipw) and score_u == "ATE"

    def _normalize_ipw_terms(
        self,
        d: np.ndarray,
        m_hat: np.ndarray,
        score: Optional[str] = None,
    ) -> np.ndarray:
        """Return d_k / m_k with score-aware Hajek column normalization."""
        return _normalize_multiclass_ipw_terms(
            d=d,
            m_hat=m_hat,
            normalize_ipw=self._use_normalized_ipw(score=score),
        )

    def _initialize_default_learners_for_fit(self, y_is_binary: bool) -> None:
        """Initialize default CatBoost nuisances when users do not provide learners."""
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
        if self.ml_g is None:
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

        for estimator, is_default in ((self.ml_g, self._ml_g_is_default), (self.ml_m, self._ml_m_is_default)):
            if not is_default or estimator is None:
                continue
            if not hasattr(estimator, "get_params") or not hasattr(estimator, "set_params"):
                continue
            params = estimator.get_params(deep=False)
            if params.get("thread_count", None) == -1:
                estimator.set_params(thread_count=1)

    def _ensure_learners_available(self) -> None:
        if self.ml_g is None or self.ml_m is None:
            raise ValueError("ml_g and ml_m must be provided (either as defaults or in __init__).")

    def _validate_fit_config(self) -> None:
        """Validate fit-time config before running expensive cross-fitting."""
        if (not _safe_is_classifier(self.ml_m)) or (not hasattr(self.ml_m, "predict_proba")):
            raise ValueError("ml_m must be a classifier with predict_proba() for valid multiclass propensity scores.")
        if _safe_is_classifier(self.ml_g) and not hasattr(self.ml_g, "predict_proba"):
            raise ValueError("An outcome classifier must support predict_proba() for conditional means.")
        if self.n_rep != 1:
            raise NotImplementedError("IRM currently supports n_rep=1 only.")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if self.trimming_rule not in {"truncate"}:
            raise ValueError("Only trimming_rule='truncate' is supported")
        if not np.isfinite(self.trimming_threshold) or not (0.0 <= self.trimming_threshold < 0.5):
            raise ValueError("trimming_threshold must be finite and in [0, 0.5).")
        if self.trimming_threshold >= (1.0 / self.n_treatments):
            raise ValueError(
                f"trimming_threshold must be < 1/K for multiclass renormalized trimming; "
                f"got threshold={self.trimming_threshold} with K={self.n_treatments}."
            )

    def _validate_class_support(self, d_strat: np.ndarray) -> None:
        """Ensure every treatment class has enough rows for stratified cross-fitting."""
        class_counts = np.bincount(d_strat, minlength=self.n_treatments)
        if np.any(class_counts == 0):
            missing = np.where(class_counts == 0)[0].tolist()
            raise RuntimeError(
                f"Missing treatment classes in data: {missing}. Need support for all treatment columns."
            )
        min_class_count = int(class_counts.min())
        if self.n_folds > min_class_count:
            raise ValueError(
                f"n_folds={self.n_folds} exceeds minimum treatment class count={min_class_count}. "
                "Reduce n_folds or collect more data."
            )

    def _compute_sample_fingerprint(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
    ) -> Dict[str, Any]:
        """Build a compact fingerprint for the fitted sample order and contents."""
        if self.data is None or not hasattr(self.data, "df"):
            raise RuntimeError("The dataset must be available to fingerprint the fitted sample.")

        return {
            "n_obs": int(len(y)),
            "index_hash": self._hash_index(self.data.df.index),
            "x_hash": self._hash_array(X, dtype=float),
            "y_hash": self._hash_array(y, dtype=float),
            "d_hash": self._hash_array(d, dtype=int),
        }

    def _validate_current_data_matches_fit(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
    ) -> None:
        """Check the current dataset against the stored fit-time fingerprint."""
        expected_n = int(self.g_hat_.shape[0])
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
                "The underlying dataset changed after fit(). Refit the model."
            )

    def _store_fit_sample(self, X: np.ndarray, y: np.ndarray, d: np.ndarray) -> None:
        """Retain the independent arrays built by _check_data for this fit."""
        self._fit_sample_fingerprint_ = self._compute_sample_fingerprint(X=X, y=y, d=d)
        self._y = y
        self._d = d
        self._fit_user_id_name_ = self.data.user_id_name
        self._fit_row_index_ = self.data.df.index.copy()
        self._fit_index_ = (
            pd.Index(self.data.df[self._fit_user_id_name_].copy(), name=self._fit_user_id_name_)
            if self._fit_user_id_name_ else None
        )
        self._fit_user_id_hash_ = self._hash_index(self._fit_index_) if self._fit_index_ is not None else None
        self._fit_treatment_names_ = tuple(self.data.treatment_names)
        self._fit_outcome_name_ = self.data.outcome_name
        self._fit_confounder_names_ = tuple(self.data.confounders)
        self._X = X if self.store_diagnostics else None

    def _store_cross_fitted_predictions(
        self,
        *,
        g_hat: np.ndarray,
        m_hat: np.ndarray,
        folds: np.ndarray,
    ) -> None:
        """Validate and store cross-fitted nuisance predictions."""
        if not (np.isfinite(m_hat).all() and np.isfinite(g_hat).all()):
            raise RuntimeError("Cross-fitted predictions must be finite.")
        self.g_hat_ = g_hat
        self.m_hat_ = _trim_multiclass_propensity(m_hat, self.trimming_threshold)
        # Benchmarks reuse the actual split, including fits without a seed or diagnostics.
        self._full_sample_folds_ = folds
        if self.store_diagnostics:
            self.folds_ = folds
            self.m_hat_raw_ = m_hat
        else:
            self.folds_ = None
            self.m_hat_raw_ = None

    def _resolve_estimation_targets(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return fit-time outcomes and treatments for ATE/ATTE estimation."""
        if self._y is not None and self._d is not None:
            return self._y, self._d

        X, y, d, _, _ = self._check_data()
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

        X, y, d, _, _ = self._check_data()
        self._validate_current_data_matches_fit(X=X, y=y, d=d)
        return X

    def _fit_one_outcome_nuisance(
        self,
        *,
        k: int,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        d_tr_labels: np.ndarray,
        X_te: np.ndarray,
        y_is_binary: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Fit arm-specific outcome nuisance g_k(x) and predict on held-out fold."""
        treatment_mask_train = (d_tr_labels == k)
        if not np.any(treatment_mask_train):
            treatment_name = self.data.treatment_names[k]
            raise RuntimeError(
                f"IRM: A CV fold has no observations for treatment '{treatment_name}' "
                "in the training split. This violates nuisance estimation requirements. "
                "Consider reducing n_folds or increasing sample size."
            )
        X_g, y_g = X_tr[treatment_mask_train], y_tr[treatment_mask_train]

        if (y_is_binary or _safe_is_classifier(self.ml_g)) and np.all(y_g == y_g[0]):
            return np.full(X_te.shape[0], y_g[0], dtype=float), None

        model_g = clone(self.ml_g)
        model_g.fit(X_g, y_g)

        pred_g = _predict_outcome_mean(model_g, X_te, y_is_binary=y_is_binary)
        if y_is_binary:
            pred_g = np.clip(pred_g, 1e-12, 1 - 1e-12)
        importance = None
        if self.store_diagnostics:
            importance = _extract_native_feature_importance(model_g, n_features=X_tr.shape[1])
        return pred_g, importance

    def _fit_nuisances_for_fold(
        self,
        *,
        fold_id: int,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        d_strat: np.ndarray,
        y_is_binary: bool,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, dict | None]:
        """Fit nuisance models for one fold and return held-out predictions."""
        X_tr, y_tr = X[train_idx], y[train_idx]
        d_tr_labels = d_strat[train_idx]
        X_te = X[test_idx]

        # Propensity nuisance m_k(x): multiclass probabilities over treatment arms.
        train_classes = np.unique(d_tr_labels)
        if train_classes.size != self.n_treatments:
            missing = [k for k in range(self.n_treatments) if k not in set(train_classes.tolist())]
            raise RuntimeError(
                "A CV fold has no observations for treatment classes "
                f"{missing}. Reduce n_folds or increase sample size."
            )
        model_m = clone(self.ml_m)
        model_m.fit(X_tr, d_tr_labels)
        m_te = _predict_propensity_matrix(model_m, X_te, n_treatments=self.n_treatments)
        importances = None
        if self.store_diagnostics:
            importances = {"m": _extract_native_feature_importance(model_m, n_features=X_tr.shape[1])}

        # Outcome nuisances g_k(x): one model per treatment arm.
        g_te = np.empty((X_te.shape[0], self.n_treatments), dtype=float)
        for k in range(self.n_treatments):
            g_te[:, k], importance = self._fit_one_outcome_nuisance(
                k=k,
                X_tr=X_tr,
                y_tr=y_tr,
                d_tr_labels=d_tr_labels,
                X_te=X_te,
                y_is_binary=y_is_binary,
            )
            if importances is not None:
                importances[f"g{k}"] = importance

        return fold_id, test_idx, g_te, m_te, importances

    def _cross_fit_nuisances(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        d: np.ndarray,
        y_is_binary: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run cross-fitting for propensity and arm-specific outcome nuisances."""
        n = X.shape[0]
        g_hat = np.full((n, self.n_treatments), np.nan, dtype=float)
        m_hat = np.full((n, self.n_treatments), np.nan, dtype=float)
        # Without diagnostics only benchmark refits need this row-to-fold map.
        fold_dtype = int if self.store_diagnostics else np.min_scalar_type(-int(self.n_folds))
        folds = np.full(n, -1, dtype=fold_dtype)

        d_strat = d.argmax(axis=1)
        self._validate_class_support(d_strat)

        fixed = getattr(self, "_fixed_fold_assignments_", None)
        if fixed is None:
            skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
            splits = skf.split(X, d_strat)
        else:
            fixed = np.asarray(fixed)
            if fixed.shape != (n,) or not np.array_equal(np.unique(fixed), np.arange(self.n_folds)):
                raise ValueError("Fixed fold assignments must cover every observation and every fold id.")
            splits = ((np.flatnonzero(fixed != i), np.flatnonzero(fixed == i)) for i in range(self.n_folds))

        if self.n_jobs == 1:
            fold_results = (
                self._fit_nuisances_for_fold(
                    fold_id=i,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    X=X,
                    y=y,
                    d_strat=d_strat,
                    y_is_binary=y_is_binary,
                )
                for i, (train_idx, test_idx) in enumerate(splits)
            )
        else:
            fold_results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(self._fit_nuisances_for_fold)(
                    fold_id=i,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    X=X,
                    y=y,
                    d_strat=d_strat,
                    y_is_binary=y_is_binary,
                )
                for i, (train_idx, test_idx) in enumerate(splits)
            )

        fold_importances = []
        for fold_id, test_idx, g_te, m_te, importances in fold_results:
            folds[test_idx] = fold_id
            g_hat[test_idx] = g_te
            m_hat[test_idx] = m_te
            if importances is not None:
                fold_importances.append(importances)

        if self.store_diagnostics:
            self.feature_importance_ = _summarize_fold_feature_importances(
                list(self.data.confounders), ["m", *(f"g{k}" for k in range(self.n_treatments))],
                fold_importances, n_features=X.shape[1],
            )
        return g_hat, m_hat, folds

    def fit(
        self,
        data: Optional[CausalData | MultiCausalData] = None,
        *,
        store_diagnostics: Optional[bool] = None,
    ) -> "MultiTreatmentIRM":
        """Cross-fit a multiclass propensity model and arm-specific outcome models.

        Parameters
        ----------
        data : CausalData or MultiCausalData, optional
            One-hot data with a control at index zero and at least one active
            arm. If omitted, use the data already supplied to the estimator.
        store_diagnostics : bool, optional
            Update the estimator's diagnostic retention setting. If omitted,
            use its current setting.

        Returns
        -------
        MultiTreatmentIRM
            The fitted estimator. Call ``estimate()`` to compute effects.
        """
        # A fresh fit invalidates all prior estimates, even if training fails.
        for name in (
            "g_hat_", "m_hat_", "coef_", "se_", "psi_", "psi_a_", "psi_b_",
            "t_stat_", "pval_", "confint_", "summary_", "sensitivity_result",
            "sensitivity_summary", "_estimate_alpha_", "_fit_index_", "_fit_row_index_", "_fit_user_id_name_",
            "_fit_treatment_names_", "_fit_outcome_name_", "_fit_confounder_names_", "n_treatments",
        ):
            self.__dict__.pop(name, None)
        self.score = "ATE"
        self.normalize_ipw_effective_ = bool(self.normalize_ipw)
        self._X = self._y = self._d = None
        self.feature_importance_ = None
        self._fit_sample_fingerprint_ = self.m_hat_raw_ = self.folds_ = None
        self._full_sample_folds_ = None
        if data is not None:
            self.data = data
        if store_diagnostics is not None:
            self.store_diagnostics = bool(store_diagnostics)
        self._fit_store_diagnostics_ = bool(self.store_diagnostics)
        if self.data is None:
            raise ValueError("Provide one-hot CausalData or MultiCausalData in the constructor or fit(data).")
        X, y, d, y_is_binary, n_treatments = self._check_data()
        self.n_treatments = n_treatments

        self._initialize_default_learners_for_fit(y_is_binary=y_is_binary)
        self._ensure_learners_available()
        self._configure_default_learner_parallelism()
        self._validate_fit_config()

        g_hat, m_hat_raw, folds = self._cross_fit_nuisances(X=X, y=y, d=d, y_is_binary=y_is_binary)
        self._store_fit_sample(X=X, y=y, d=d)
        self._store_cross_fitted_predictions(g_hat=g_hat, m_hat=m_hat_raw, folds=folds)
        return self

    def _validate_estimate_request(self, score: str, alpha: float) -> str:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        score_u = str(score).upper()
        if score_u not in {"ATE", "ATTE", "GATE", "GATET"}:
            raise RuntimeError("Only ATE, ATTE, GATE and GATET are supported")
        return score_u

    def _compute_score_terms(
        self,
        *,
        y: np.ndarray,
        d: np.ndarray,
        g_hat: np.ndarray,
        m_hat: np.ndarray,
        score: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute orthogonal score building blocks for multi-arm ATE or ATTE contrasts."""
        y_col = y.reshape(-1, 1)
        u = y_col - g_hat
        score_u = str(self.score if score is None else score).upper()
        h = self._normalize_ipw_terms(d, m_hat, score=score_u)
        if score_u == "ATE":
            psi_a = -np.ones(y.shape[0], dtype=float)
            arm_signals = g_hat + _ipw_residual_signal(
                u, h, normalize_ipw=self._use_normalized_ipw(score_u),
            )
            psi_b = arm_signals[:, 1:] - arm_signals[:, [0]]
        else:
            psi_a, psi_b = self._compute_atte_score_terms(y, d, g_hat, m_hat)
        return y_col, u, h, psi_a, psi_b

    @staticmethod
    def _compute_atte_score_terms(
        y: np.ndarray, d: np.ndarray, g_hat: np.ndarray, m_hat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Only the baseline outcome regression enters the pairwise ATTE scores."""
        pk = d[:, 1:].mean(axis=0)
        if np.any(pk <= 0.0):
            raise RuntimeError("ATTE requested but some active treatment arms have zero sample share.")
        e0_hat = m_hat[:, 0]
        if np.any(~np.isfinite(e0_hat)) or np.any(e0_hat <= np.finfo(float).tiny):
            raise RuntimeError(
                "ATTE requested but baseline propensity m_hat[:, 0] is numerically zero after trimming/clipping. "
                "Increase trimming_threshold or inspect overlap."
            )
        residual0 = y - g_hat[:, 0]
        psi_a = d[:, 1:] / -pk
        psi_b = np.empty_like(psi_a)
        for j in range(len(pk)):
            ratio = m_hat[:, j + 1] / e0_hat
            if np.any(~np.isfinite(ratio)):
                raise RuntimeError("ATTE requested but the e_k/e_0 ratio contains non-finite values.")
            psi_b[:, j] = -psi_a[:, j] * residual0 - (d[:, 0] / pk[j]) * ratio * residual0
        return psi_a, psi_b

    def _solve_moment_and_inference(
        self,
        *,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
        alpha: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve E_n[psi_a * theta + psi_b] = 0 and compute Wald inference."""
        n = psi_a.shape[0]
        psi_a_columns = psi_a[:, None] if psi_a.ndim == 1 else psi_a
        J = np.mean(psi_a_columns, axis=0)
        if np.any(np.abs(J) < 1e-16):
            theta_hat = np.full(self.n_treatments - 1, np.nan, dtype=float)
            influence = np.zeros((n, self.n_treatments - 1), dtype=float)
            se = np.full(self.n_treatments - 1, np.nan, dtype=float)
        else:
            theta_hat = -np.mean(psi_b, axis=0) / J
            influence = psi_a_columns * theta_hat
            influence += psi_b
            influence /= -J
            var = (
                np.var(influence, axis=0, ddof=1) / n
                if n > 1
                else np.full(influence.shape[1], np.nan, dtype=float)
            )
            se = np.sqrt(np.maximum(var, 0.0))

        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = theta_hat / se
        pval = 2 * norm.sf(np.abs(t_stat))
        z = float(norm.ppf(1 - alpha / 2.0))
        ci_low = theta_hat - z * se
        ci_high = theta_hat + z * se
        return theta_hat, influence, se, t_stat, pval, ci_low, ci_high, z

    def _compute_relative_effect_inference(
        self,
        *,
        theta_hat: np.ndarray,
        influence: np.ndarray,
        y_col: np.ndarray,
        d: np.ndarray,
        g_hat: np.ndarray,
        ate_control_signal: Optional[np.ndarray],
        m_hat: np.ndarray,
        z: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Compute each relative effect from the joint row-level influence."""
        n = len(y_col)
        tau_rel = np.full_like(theta_hat, np.nan)
        margin = np.full_like(theta_hat, np.nan)
        unstable = []
        if ate_control_signal is not None:
            # All ATE contrasts share the same baseline population.
            control_mean_by_arm = None
            mu_c = float(ate_control_signal.mean())
            control_if = ate_control_signal - mu_c
            control_se = np.std(control_if, ddof=1) / np.sqrt(n)
        else:
            control_mean_by_arm = np.empty_like(theta_hat)
            g0 = g_hat[:, 0]
            residual0 = y_col[:, 0] - g0

        for j, theta in enumerate(theta_hat):
            if control_mean_by_arm is not None:
                # ATTE conditions on recipients of this active arm. Its baseline
                # is a ratio with the same estimated treatment share as ATTE.
                k = j + 1
                pk = d[:, k].mean()
                treated_weights = d[:, k] / pk
                control_weights = (d[:, 0] / pk) * (m_hat[:, k] / m_hat[:, 0])
                control_signal = treated_weights * g0 + control_weights * residual0
                mu_c = float(control_signal.mean())
                control_mean_by_arm[j] = mu_c
                control_if = control_signal - treated_weights * mu_c
                control_se = np.std(control_if, ddof=1) / np.sqrt(n)

            if (
                not np.isfinite(mu_c) or mu_c == 0.0 or abs(mu_c) < self.relative_baseline_min
                or not np.isfinite(control_se) or abs(mu_c) <= z * control_se
            ):
                unstable.append(j + 1)
                continue
            ratio = theta / mu_c
            tau_rel[j] = 100.0 * ratio
            relative_if = ((influence[:, j] - ratio * control_if) / mu_c) * 100.0
            margin[j] = z * np.std(relative_if, ddof=1) / np.sqrt(n)

        if unstable:
            names = getattr(self, "_fit_treatment_names_", self.data.treatment_names)
            warnings.warn(
                f"Relative effects are undefined for arms {[names[k] for k in unstable]}: the counterfactual "
                "baseline is too small, non-finite, or its confidence interval contains zero.",
                RuntimeWarning, stacklevel=2,
            )
        return tau_rel, tau_rel - margin, tau_rel + margin, control_mean_by_arm

    def _diagnostic_sample_fingerprint(self) -> Optional[Dict[str, Any]]:
        """Publish the fit snapshot with the identity column, including on detached estimates."""
        fingerprint = getattr(self, "_fit_sample_fingerprint_", None)
        if fingerprint is None or not hasattr(self, "_fit_user_id_hash_"):
            return fingerprint
        return dict(fingerprint, user_id_name=self._fit_user_id_name_, user_id_hash=self._fit_user_id_hash_)

    def _build_estimate_diagnostic_data(
        self,
        *,
        diagnostic_data: bool,
        y_col: np.ndarray,
        d: np.ndarray,
        g_hat: np.ndarray,
        m_hat: np.ndarray,
        psi_b: np.ndarray,
        influence: np.ndarray,
        score: str,
        normalize_ipw_effective: bool,
        x: Optional[np.ndarray],
    ) -> Optional[MultiUnconfoundednessDiagnosticData]:
        if (not diagnostic_data) or x is None:
            return None
        sens_elements = self._sensitivity_element_est(
            y=y_col, d=d, g_hat=g_hat, m_hat=m_hat, psi=influence
        )
        diag = MultiUnconfoundednessDiagnosticData(
            treatment_names=list(getattr(self, "_fit_treatment_names_", self.data.treatment_names)),
            x_names=list(getattr(self, "_fit_confounder_names_", self.data.confounders)),
            sample_fingerprint=self._diagnostic_sample_fingerprint(),
            m_hat=m_hat,
            m_hat_raw=getattr(self, "m_hat_raw_", None),
            d=d,
            y=y_col,
            x=np.asarray(x, dtype=float),
            g_hat=g_hat,
            psi_b=psi_b,
            folds=self.folds_,
            feature_importance=getattr(self, "feature_importance_", None),
            trimming_threshold=self.trimming_threshold,
            normalize_ipw=normalize_ipw_effective,
            score=score,
            **sens_elements,
        )
        diag._model = self
        return diag

    def estimate(
        self,
        score: str = "ATE",
        alpha: float = 0.05,
        diagnostic_data: bool = True,
        *,
        groups: Optional[pd.DataFrame | pd.Series | np.ndarray] = None,
        cov_type: str = "HC3",
    ) -> MultiCausalEstimate | MultiGateEstimate:
        """Estimate pairwise baseline contrasts for each active treatment arm.

        Parameters
        ----------
        score : {"ATE", "ATTE", "GATE", "GATET"}, default "ATE"
            Target estimand. ``"ATE"`` estimates pairwise average treatment effects
            for each active arm versus baseline arm 0. ``"ATTE"`` estimates the
            corresponding pairwise average treatment effect on the treated for each
            active arm versus baseline arm 0 using the orthogonal / doubly robust
            ATTE score.
        alpha : float, default 0.05
            Two-sided significance level used for Wald confidence intervals.
        diagnostic_data : bool, default True
            Attach a diagnostic payload if the fit used ``store_diagnostics=True``.
        groups : pandas Series, DataFrame or numpy array, optional
            Required for GATE/GATET: a pre-treatment partition based on the
            adjustment covariates. Indexed labels are aligned to fit-time user
            IDs; row-indexed labels require an unchanged row-to-ID mapping.
            One-dimensional arrays follow the original fit-time row order.
            Set the dataset's ``user_id`` column before fitting.
        cov_type : {"HC0", "HC1", "HC2", "HC3"}, default "HC3"
            Subgroup covariance correction, ignored for ATE/ATTE. GATE averages
            over all subgroup members; GATET targets recipients of each arm.
            Subgroup estimation uses canonical, unnormalized scores and leaves
            cached global estimates unchanged. Inference is pointwise.

        Returns
        -------
        MultiCausalEstimate or MultiGateEstimate
            ATE/ATTE returns one effect per active arm, including relative
            effects. GATE/GATET returns group-by-arm absolute effects and joint
            covariance; ``for_treatment(name)`` extracts a ``GateEstimate`` for
            existing subgroup contrasts and plotting. Both include pointwise
            confidence intervals, p-values and optional diagnostic payloads.
            ATE/ATTE also report a Bonferroni-adjusted significance flag across
            all active-arm contrasts.
        """
        check_is_fitted(self, attributes=["g_hat_", "m_hat_"])
        score_u = self._validate_estimate_request(score=score, alpha=alpha)
        if score_u in {"GATE", "GATET"}:
            from ._multi_gate import _estimate_multi_gate

            return _estimate_multi_gate(
                self, score=score_u, groups=groups, alpha=alpha,
                cov_type=cov_type, diagnostic_data=diagnostic_data,
            )
        self.score = score_u
        normalize_ipw_effective = self._use_normalized_ipw(score=score_u)
        self.normalize_ipw_effective_ = normalize_ipw_effective

        y, d = self._resolve_estimation_targets()
        g_hat, m_hat = self.g_hat_, self.m_hat_
        if score_u == "ATE":
            y_col, u, h, psi_a, psi_b = self._compute_score_terms(
                y=y, d=d, g_hat=g_hat, m_hat=m_hat, score=score_u,
            )
            ate_control_signal = g_hat[:, 0] + _ipw_residual_signal(
                u[:, 0], h[:, 0], normalize_ipw=normalize_ipw_effective,
            )
            del u, h
        else:
            y_col = y[:, None]
            psi_a, psi_b = self._compute_atte_score_terms(y, d, g_hat, m_hat)
            ate_control_signal = None
        theta_hat, influence, se, t_stat, pval, ci_low, ci_high, z = self._solve_moment_and_inference(
            psi_a=psi_a, psi_b=psi_b, alpha=alpha
        )
        tau_rel, ci_low_rel, ci_high_rel, control_mean_by_arm = self._compute_relative_effect_inference(
            theta_hat=theta_hat,
            influence=influence,
            y_col=y_col,
            d=d,
            g_hat=g_hat,
            ate_control_signal=ate_control_signal,
            m_hat=m_hat,
            z=z,
        )
        has_fit_features = getattr(self, "_fit_store_diagnostics_", self.store_diagnostics)
        x = self._resolve_diagnostic_features() if (diagnostic_data and has_fit_features) else None
        diag = self._build_estimate_diagnostic_data(
            diagnostic_data=diagnostic_data,
            y_col=y_col,
            d=d,
            g_hat=g_hat,
            m_hat=m_hat,
            psi_b=psi_b,
            influence=influence,
            score=score_u,
            normalize_ipw_effective=normalize_ipw_effective,
            x=x,
        )
        treatment_cols = list(getattr(self, "_fit_treatment_names_", self.data.treatment_names))
        baseline_treatment = treatment_cols[0]
        active_treatments = treatment_cols[1:]
        contrast_labels = [f"{t} vs {baseline_treatment}" for t in active_treatments]

        arm_counts = d.sum(axis=0, dtype=int)
        arm_means = np.array([
            y[d[:, k] == 1].mean() if count else np.nan
            for k, count in enumerate(arm_counts)
        ])

        results = MultiCausalEstimate(
            estimand=score_u,
            model=self._model_name,
            model_options={
                "n_folds": self.n_folds,
                "n_rep": self.n_rep,
                "normalize_ipw": normalize_ipw_effective,
                "normalize_ipw_requested": self.normalize_ipw,
                "normalize_ipw_effective": normalize_ipw_effective,
                "se_approx_hajek": False,
                "trimming_rule": self.trimming_rule,
                "trimming_threshold": self.trimming_threshold,
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "std_error": se,
                "t_stat": t_stat,
            },
            value=theta_hat,
            ci_upper_absolute=ci_high,
            ci_lower_absolute=ci_low,
            value_relative=tau_rel,
            ci_upper_relative=ci_high_rel,
            ci_lower_relative=ci_low_rel,
            alpha=alpha,
            p_value=pval,
            is_significant=pval < alpha,
            is_significant_bonferroni=pval < alpha / len(active_treatments),
            n_treated=int(arm_counts[1:].sum()),
            n_control=int(arm_counts[0]),
            outcome=getattr(self, "_fit_outcome_name_", self.data.outcome_name),
            treatment=treatment_cols,
            n_treated_by_arm=arm_counts[1:],
            treatment_mean=arm_means[1:],
            control_mean=float(arm_means[0]),
            control_mean_by_arm=control_mean_by_arm,
            contrast_labels=contrast_labels,
            confounders=list(getattr(self, "_fit_confounder_names_", self.data.confounders)),
            time=datetime.now().strftime("%Y-%m-%d"),
            diagnostic_data=diag,
        )

        # Cache inference artifacts for downstream diagnostics/sensitivity APIs.
        self.psi_a_ = psi_a
        self.psi_b_ = psi_b
        self.psi_ = influence
        self.coef_ = np.array(theta_hat)
        self.se_ = np.array(se)
        self.t_stat_ = np.array(t_stat)
        self.pval_ = np.array(pval)
        self.confint_ = np.array([ci_low, ci_high])
        self._estimate_alpha_ = results.alpha
        self.summary_ = results.summary()
        self.__dict__.pop("sensitivity_result", None)
        self.__dict__.pop("sensitivity_summary", None)
        return results

    def gate(
        self,
        groups: pd.DataFrame | pd.Series | np.ndarray,
        alpha: float = 0.05,
        cov_type: str = "HC3",
        *,
        diagnostic_data: bool = True,
    ) -> MultiGateEstimate:
        """Estimate subgroup ATEs for each active arm versus baseline; see ``estimate``."""
        return self.estimate(
            score="GATE", groups=groups, alpha=alpha,
            cov_type=cov_type, diagnostic_data=diagnostic_data,
        )

    def gatet(
        self,
        groups: pd.DataFrame | pd.Series | np.ndarray,
        alpha: float = 0.05,
        cov_type: str = "HC3",
        *,
        diagnostic_data: bool = True,
    ) -> MultiGateEstimate:
        """Estimate subgroup effects among recipients of each active arm versus baseline."""
        return self.estimate(
            score="GATET", groups=groups, alpha=alpha,
            cov_type=cov_type, diagnostic_data=diagnostic_data,
        )

    @property
    def diagnostics_(self) -> Dict[str, Any]:
        """Return cross-fitted nuisance predictions and available diagnostics.

        Returns
        -------
        dict
            ``m_hat`` and ``g_hat`` are the effective propensity and outcome
            prediction matrices in fitted arm order, with one column per arm
            including the control. ``m_hat_raw`` contains pre-trimming propensity
            predictions, ``folds`` contains row-aligned fold IDs, and
            ``feature_importance`` contains the available native importance
            summaries. These three diagnostic entries may be ``None``.
        """
        check_is_fitted(self, attributes=["m_hat_", "g_hat_"])
        return {
            "m_hat": self.m_hat_,
            "m_hat_raw": getattr(self, "m_hat_raw_", None),
            "g_hat": self.g_hat_,
            "feature_importance": getattr(self, "feature_importance_", None),
            "folds": self.folds_,
        }

    def _sensitivity_element_est(
            self,
            y: Optional[np.ndarray] = None,
            d: Optional[np.ndarray] = None,
            g_hat: Optional[np.ndarray] = None,
            m_hat: Optional[np.ndarray] = None,
            psi: Optional[np.ndarray] = None,
    ) -> dict:
        if any(getattr(self, attr, None) is None for attr in ["g_hat_", "m_hat_"]):
            raise RuntimeError("Model must be fitted before sensitivity analysis.")
        score = str(getattr(self, "score", "ATE")).upper()
        if score not in {"ATE", "ATTE"}:
            raise RuntimeError("Sensitivity elements require an ATE or ATTE estimate.")

        if y is None or d is None:
            y_cached, d_cached = self._resolve_estimation_targets()
            if y is None:
                y = y_cached
            if d is None:
                d = d_cached

        from ._sensitivity_core import compute_multi_sensitivity_elements

        return compute_multi_sensitivity_elements(
            y=y, d=d, m_hat=self.m_hat_ if m_hat is None else m_hat, g_hat=self.g_hat_ if g_hat is None else g_hat,
            psi=getattr(self, "psi_", None) if psi is None else psi, score=score, normalize_ipw=self.normalize_ipw,
        )

    def sensitivity_analysis(
            self,
            cf_y: Optional[float] = None,
            cf_d: Any = None,
            rho: Any = 1.0,
            H0: float = 0.0,
            alpha: float = 0.05,
            *,
            r2_y: Optional[float] = None,
            r2_d: Any = None,
    ) -> "MultiTreatmentIRM":
        """Compute pointwise sensitivity results for the latest ATE or ATTE.

        Parameters
        ----------
        cf_y : float, optional
            Share of residual outcome variation explained by the omitted
            confounder, in [0, 1). Defaults to zero.
        cf_d : float or array-like, optional
            Riesz-representer strength in [0, 1). Pass a scalar shared across
            contrasts or one value per active arm in fitted order. Defaults to zero.
        rho : float or array-like, default 1.0
            Correlation of the omitted components in [-1, 1], shared across
            contrasts or specified per active arm in fitted order.
        H0 : float, default 0.0
            Null effect used to compute robustness values.
        alpha : float, default 0.05
            Significance level for the pointwise confidence intervals.
        r2_y, r2_d : float or array-like, optional
            Deprecated aliases for ``cf_y`` and ``cf_d``, respectively. Each
            alias follows the same input rules as its corresponding parameter.

        Returns
        -------
        MultiTreatmentIRM
            The estimator with ``sensitivity_result`` and
            ``sensitivity_summary`` populated.
        """
        from causalis.scenarios.unconfoundedness.refutation.unconfoundedness.sensitivity import (
            sensitivity_analysis as sa_fn,
        )

        sa_fn(self, cf_y=cf_y, cf_d=cf_d, r2_y=r2_y, r2_d=r2_d, rho=rho, H0=H0, alpha=alpha)

        return self

    def confint(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Return pointwise intervals at the last estimated or requested confidence level."""
        check_is_fitted(self, attributes=["confint_"])
        if alpha is None:
            lower, upper = self.confint_
        else:
            if not (0 < alpha < 1):
                raise ValueError("alpha must be in (0,1)")
            margin = norm.ppf(1 - alpha / 2) * self.se_
            lower, upper = self.coef_ - margin, self.coef_ + margin
        treatment_cols = getattr(self, "_fit_treatment_names_", self.data.treatment_names)
        contrast_labels = [f"{t} vs {treatment_cols[0]}" for t in treatment_cols[1:]]
        return pd.DataFrame(
            {
                "lower": lower,
                "upper": upper,
            },
            index=contrast_labels,
        )

    def __repr__(self) -> str:
        """Concise representation of MultiTreatmentIRM to avoid verbose learner output."""
        status = "fitted" if hasattr(self, "g_hat_") else "unfitted"
        return f"MultiTreatmentIRM(status='{status}', n_folds={self.n_folds}, random_state={self.random_state})"

    _repr_html_ = None
    _repr_mimebundle_ = None
