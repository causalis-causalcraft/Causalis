from __future__ import annotations

import numpy as np
from scipy.optimize import root
from dataclasses import dataclass, field
from typing import Dict, Optional, Union, List, Callable, Any

from causalis.data_contracts import CausalData
from causalis.data_contracts.multicausaldata import MultiCausalData as MultiCausalData
from ._structural import _StructuralGenerator, _marginal_probabilities, _predictor, _softmax


def _arm_values(value, n_arms: int, name: str) -> np.ndarray:
    """Expand scalar and active-arm specifications, with control in column zero."""
    if value is None:
        return np.zeros(n_arms)
    if np.isscalar(value):
        active = np.full(n_arms - 1, float(value))
        return np.concatenate(([0.0], active))
    values = np.asarray(value, dtype=float).reshape(-1)
    if values.size == n_arms - 1:
        return np.concatenate(([0.0], values))
    if values.size != n_arms:
        raise ValueError(f"{name} must be scalar, length K, or length K-1")
    return values.copy()


def _arm_functions(value, n_arms: int, name: str) -> list:
    if value is None:
        return [None] * n_arms
    if callable(value):
        return [None] + [value] * (n_arms - 1)
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a callable or list of callables")
    if len(value) == n_arms - 1:
        return [None] + value
    if len(value) != n_arms:
        raise ValueError(f"{name} list must have length K or K-1")
    return value


@dataclass(slots=True)
class MultiCausalDatasetGenerator(_StructuralGenerator):
    """
    Generate synthetic causal datasets with multi-class (one-hot) treatments.

    Treatment assignment is modeled via a multinomial logistic (softmax) model:
        P(D=k | X, U) = softmax_k(alpha_d[k] + f_k(X) + u_strength_d[k] * U)

    Outcome depends on confounders and the assigned treatment class:
        outcome_type = "continuous":
            Y = alpha_y + f_y(X) + u_strength_y * U + sum_k D_k * (theta_k + tau_k(X)) + eps
        outcome_type = "binary":
            logit P(Y=1|X,D,U) = alpha_y + f_y(X) + u_strength_y * U + sum_k D_k * (theta_k + tau_k(X))
        outcome_type = "poisson":
            log E[Y|X,D,U] = alpha_y + f_y(X) + u_strength_y * U + sum_k D_k * (theta_k + tau_k(X))
        outcome_type = "gamma":
            log E[Y|X,D,U] = alpha_y + f_y(X) + u_strength_y * U + sum_k D_k * (theta_k + tau_k(X))

    Parameters
    ----------
    n_treatments : int, default=3
        Number of treatment classes (including control). Column 0 is treated as control.
        Conditional on the sampled covariate matrix and latent draws, the
        assignments are independent categorical draws. A small sample can omit
        an arm, in which case conversion to CausalData raises a validation error.
    d_names : list of str, optional
        Names of treatment columns. If None, uses ["d_0", "d_1", ...].
    theta : float or array-like, optional
        Constant treatment effects on the link scale for each class.
        If scalar, applied to all non-control classes (control effect = 0).
        If length K-1, prepends 0 for control. If length K, uses as provided.
    tau : callable or list of callables, optional
        Heterogeneous effects for each class. If callable, applied to non-control classes.
        Effects are additive with theta on the link scale:
        tau_link_k(X) = theta_k + tau_k(X).
    beta_y : array-like, optional
        Linear coefficients for baseline outcome f_y(X).
    g_y : callable, optional
        Nonlinear baseline outcome function g_y(X).
    alpha_y : float, default=0.0
        Outcome intercept on link scale.
    sigma_y : float, default=1.0
        Std dev for continuous outcomes.
    outcome_type : {"continuous", "binary", "poisson", "gamma"}, default="continuous"
        Outcome family.
    gamma_shape : float, default=2.0
        Shape parameter for gamma outcomes.
    u_strength_y : float, default=0.0
        Strength of unobserved confounder in outcome.
    confounder_specs : list of dict, optional
        Schema for generating confounders (same format as CausalDatasetGenerator).
    k : int, default=5
        Number of confounders if confounder_specs is None.
    x_sampler : callable, optional
        Custom sampler (n, k, seed) -> X ndarray. Each draw receives a fresh,
        reproducible seed independent of the structural noise.
    use_copula : bool, default=False
        If True and confounder_specs provided, use Gaussian copula for X.
    copula_corr : array-like, optional
        Correlation matrix for copula.
    beta_d : array-like or list, optional
        Linear coefficients for treatment assignment. If array of shape (k,),
        applies to all non-control classes. If shape (K,k), uses per class.
    g_d : callable or list of callables, optional
        Nonlinear treatment score per class. If callable, applies to non-control classes.
    alpha_d : float or array-like, optional
        Intercepts for treatment scores. If scalar, applies to non-control classes.
    u_strength_d : float or array-like, default=0.0
        Unobserved confounder strength in treatment assignment.
        If scalar, interpreted as [0, c, c, ...] so latent U perturbs non-control
        classes relative to control (and does not cancel in softmax).
    propensity_sharpness : float, default=1.0
        Scales treatment scores to adjust overlap.
    target_d_rate : array-like, optional
        Positive weights for the marginal class probabilities (length K).
        Calibrates the intercepts so the mean propensity over the sampled X,
        integrating over standard normal U, matches the normalized weights.
    include_oracle : bool, default=True
        Whether to include oracle columns. m and g for each arm marginalize
        its assignment probability and potential-outcome mean over latent U.
        m_obs instead conditions on the realized U.
    seed : int, optional
        Random seed.
    """
    n_treatments: int = 3
    d_names: Optional[List[str]] = None

    theta: Optional[Union[float, List[float], np.ndarray]] = 1.0
    tau: Optional[Union[Callable[[np.ndarray], np.ndarray], List[Optional[Callable[[np.ndarray], np.ndarray]]]]] = None

    beta_y: Optional[np.ndarray] = None
    g_y: Optional[Callable[[np.ndarray], np.ndarray]] = None
    alpha_y: float = 0.0
    sigma_y: float = 1.0
    outcome_type: str = "continuous"
    gamma_shape: float = 2.0
    u_strength_y: float = 0.0

    confounder_specs: Optional[List[Dict[str, Any]]] = None
    k: int = 5
    x_sampler: Optional[Callable[[int, int, int], np.ndarray]] = None
    use_copula: bool = False
    copula_corr: Optional[np.ndarray] = None

    beta_d: Optional[Union[np.ndarray, List[Optional[np.ndarray]]]] = None
    g_d: Optional[Union[Callable[[np.ndarray], np.ndarray], List[Optional[Callable[[np.ndarray], np.ndarray]]]]] = None
    alpha_d: Optional[Union[float, List[float], np.ndarray]] = None
    u_strength_d: Union[float, List[float], np.ndarray] = 0.0
    propensity_sharpness: float = 1.0
    target_d_rate: Optional[Union[List[float], np.ndarray]] = None

    include_oracle: bool = True
    seed: Optional[int] = None

    rng: np.random.Generator = field(init=False, repr=False)
    _calibrated_alpha_d: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    confounder_names_: List[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._initialize_rng()
        if self.n_treatments < 2:
            raise ValueError("n_treatments must be at least 2")
        if self.confounder_specs is not None:
            self.k = len(self.confounder_specs)
        if self.d_names is None:
            self.d_names = [f"d_{i}" for i in range(self.n_treatments)]
        if len(self.d_names) != self.n_treatments:
            raise ValueError("d_names length must match n_treatments")

    # ---------- normalization helpers ----------

    def _normalize_alpha_d(self, K: int) -> np.ndarray:
        return _arm_values(self.alpha_d, K, "alpha_d")

    def _normalize_u_strength_d(self, K: int) -> np.ndarray:
        return _arm_values(self.u_strength_d, K, "u_strength_d")

    def _normalize_beta_d(self, K: int, kx: int) -> List[Optional[np.ndarray]]:
        if self.beta_d is None:
            return [None] * K
        if isinstance(self.beta_d, list):
            vals = self.beta_d
            if len(vals) == K - 1:
                vals = [None] + vals
            if len(vals) != K:
                raise ValueError("beta_d list must have length K or K-1")
            out = []
            for v in vals:
                if v is None:
                    out.append(None)
                else:
                    arr = np.asarray(v, dtype=float).reshape(-1)
                    if arr.size != kx:
                        raise ValueError("beta_d element has incompatible size")
                    out.append(arr)
            return out
        arr = np.asarray(self.beta_d, dtype=float)
        if arr.ndim == 1:
            if arr.size != kx:
                raise ValueError("beta_d vector has incompatible size")
            return [np.zeros(kx, dtype=float)] + [arr] * (K - 1)
        if arr.ndim == 2:
            if arr.shape[1] != kx:
                raise ValueError("beta_d matrix has incompatible width")
            if arr.shape[0] == K - 1:
                arr = np.vstack([np.zeros((1, kx), dtype=float), arr])
            if arr.shape[0] != K:
                raise ValueError("beta_d matrix must have shape (K,k) or (K-1,k)")
            return [arr[i] for i in range(K)]
        raise ValueError("beta_d must be array-like or list")

    def _normalize_g_d(self, K: int) -> List[Optional[Callable[[np.ndarray], np.ndarray]]]:
        return _arm_functions(self.g_d, K, "g_d")

    def _normalize_theta(self, K: int) -> np.ndarray:
        return _arm_values(self.theta, K, "theta")

    def _normalize_tau(self, K: int) -> List[Optional[Callable[[np.ndarray], np.ndarray]]]:
        return _arm_functions(self.tau, K, "tau")

    def _calibrate_alpha_d(self, scores: np.ndarray, strengths: np.ndarray) -> np.ndarray:
        target = np.asarray(self.target_d_rate, dtype=float).reshape(-1)
        if target.size != scores.shape[1]:
            raise ValueError("target_d_rate must have length K")
        if not np.isfinite(target).all() or np.any(target <= 0):
            raise ValueError("target_d_rate must contain finite, strictly positive weights")
        target = target / target.max()
        target = target / target.sum()
        if np.any(target == 0):
            raise ValueError("target_d_rate weights are too disparate to represent positive probabilities")

        # The control score cancels in softmax; constant offsets can be absorbed
        # into the intercepts. Log odds also give rare arms a relative tolerance.
        scores = scores - scores[:, :1]
        offsets = scores.mean(axis=0)
        scores -= offsets
        strengths = strengths - strengths[0]
        log_target = np.log(target)
        target_log_odds = log_target[1:] - log_target[0]

        def log_ratio_error(active_intercepts, scaled_scores, scaled_strengths):
            alpha = np.r_[0.0, active_intercepts]
            rates = _marginal_probabilities(scaled_scores + alpha, scaled_strengths).mean(axis=0)
            gap = np.log(np.maximum(rates, np.nextafter(0.0, 1.0))) - log_target
            return gap[1:] - gap[0]

        # Saturated assignments on discrete covariates can have a numerically
        # flat Jacobian at the starting point. Fit a softer model first and
        # double its score scale until the full assignment law is recovered.
        magnitude = max(np.max(np.abs(scores)), np.max(np.abs(strengths)))
        levels = int(np.ceil(np.log2(max(1.0, magnitude / 4.0))))
        initial = target_log_odds
        for level in range(levels, -1, -1):
            scale = 2.0 ** -level
            result = root(log_ratio_error, initial, args=(scale * scores, scale * strengths), tol=1e-10)
            if not np.all(np.abs(result.fun) <= 1e-8):
                raise ValueError("Could not calibrate the assignment probabilities to target_d_rate")
            initial = target_log_odds + 2 * (result.x - target_log_odds)
        return np.r_[0.0, result.x] - offsets

    def _draw_multinomial(self, probs: np.ndarray) -> np.ndarray:
        cutoffs = np.cumsum(probs[:, :-1], axis=1)
        return (self.rng.random(len(probs))[:, None] >= cutoffs).sum(axis=1)

    def _assignment_model(self, X, U):
        K = self.n_treatments
        beta = self._normalize_beta_d(K, X.shape[1])
        nonlinear = self._normalize_g_d(K)
        scores = np.column_stack([
            _predictor(X, 0, coef, function, name="beta_d")
            for coef, function in zip(beta, nonlinear)
        ]) * self.propensity_sharpness
        alpha = self._normalize_alpha_d(K)
        strengths = self._normalize_u_strength_d(K)
        if self.target_d_rate is not None:
            if U is not None:
                self._calibrated_alpha_d = self._calibrate_alpha_d(scores, strengths)
            if self._calibrated_alpha_d is not None:
                alpha = self._calibrated_alpha_d
        return scores + alpha, strengths

    def _arm_effects(self, X):
        theta = self._normalize_theta(self.n_treatments)
        effects = np.tile(theta, (len(X), 1))
        for arm, function in enumerate(self._normalize_tau(self.n_treatments)):
            if function is not None:
                shift = np.asarray(function(X), dtype=float).reshape(-1)
                if shift.size != len(X):
                    raise ValueError("tau function returned wrong shape")
                effects[:, arm] += shift
        return effects

    def _treatment_columns(self, classes):
        return {name: (classes == arm).astype(float) for arm, name in enumerate(self.d_names)}

    def _add_oracle_columns(self, df, probabilities, observed_probabilities, effects, means):
        for arm, name in enumerate(self.d_names):
            df[f"m_{name}"] = probabilities[:, arm]
            df[f"m_obs_{name}"] = observed_probabilities[:, arm]
            df[f"tau_link_{name}"] = effects[:, arm]
        for arm, name in enumerate(self.d_names):
            df[f"g_{name}"] = means[:, arm]
        for arm, name in enumerate(self.d_names[1:], 1):
            df[f"cate_{name}"] = means[:, arm] - means[:, 0]

    def to_causal_data(
        self,
        n: int,
        confounders: Optional[Union[str, List[str]]] = None,
    ) -> CausalData:
        """Generate one-hot data and register the first arm as the control."""
        df = self.generate(n)

        if confounders is None:
            confounder_cols = list(self.confounder_names_)
        elif isinstance(confounders, str):
            confounder_cols = [confounders]
        else:
            confounder_cols = [c for c in confounders if c in df.columns]

        return CausalData(
            df=df,
            outcome="y",
            treatment_names=self.d_names,
            confounders=confounder_cols,
            control_treatment=self.d_names[0],
        )

    to_multicausal_data = to_causal_data
