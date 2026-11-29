"""
Low-level generators for single-treatment synthetic causal datasets.

The central class in this module is :class:`CausalDatasetGenerator`, which
builds observational or randomized-style data with binary treatment and
optionally exposes oracle quantities such as propensities and potential-outcome
means.

Notes
-----
This module is the lowest-level tabular DGP layer used by higher-level helpers
in :mod:`causalis.dgp.causaldata.functional` and scenario-specific wrappers.
Reach for it when you want direct control over the structural equations rather
than a pre-packaged example dataset.

Examples
--------
>>> import numpy as np
>>> from causalis.dgp.causaldata.base import CausalDatasetGenerator
>>> gen = CausalDatasetGenerator(
...     theta=1.5,
...     beta_y=np.array([0.7, -0.4]),
...     beta_d=np.array([1.0, 0.5]),
...     target_d_rate=0.35,
...     seed=3141,
...     include_oracle=True,
...     k=2,
... )
>>> df = gen.generate(200)
>>> sorted(col for col in ["y", "d", "m", "cate"] if col in df.columns)
['cate', 'd', 'm', 'y']
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from dataclasses import dataclass, field
from typing import Dict, Optional, Union, List, Callable, Any

from causalis.data_contracts.causaldata import CausalData
from .sampling import _sigmoid
from ._structural import _StructuralGenerator, _marginal_probabilities, _predictor

@dataclass(slots=True)
class CausalDatasetGenerator(_StructuralGenerator):
    """
    Generate synthetic causal inference datasets with controllable confounding,
    treatment prevalence, noise, and (optionally) heterogeneous treatment effects.

    **Data model (high level)**

    - confounders X ∈ R^k are drawn from user-specified distributions.
    - Binary treatment D is assigned by a logistic model:
        D ~ Bernoulli( sigmoid(alpha_d + f_d(X) + u_strength_d * U) ),
      where f_d(X) = (X @ beta_d + g_d(X)) * propensity_sharpness, and U ~ N(0,1) is an optional unobserved confounder.
    - Outcome Y depends on treatment and confounders with link determined by `outcome_type`:
        outcome_type = "continuous":
            Y = alpha_y + f_y(X) + u_strength_y * U + T * tau(X) + ε,  ε ~ N(0, sigma_y^2)
        outcome_type = "binary":
            logit P(Y=1|T,X,U) = alpha_y + f_y(X) + u_strength_y * U + T * tau(X)
        outcome_type = "poisson":
            log E[Y|T,X,U]     = alpha_y + f_y(X) + u_strength_y * U + T * tau(X)
        outcome_type = "gamma":
            log E[Y|T,X,U]     = alpha_y + f_y(X) + u_strength_y * U + T * tau(X)
      where f_y(X) = X @ beta_y + g_y(X), and tau(X) is either constant `theta` or a user function.
      Exponential links clip the log mean to [-20, 20] before exponentiation.
      Oracle means apply the same clipping inside the expectation over U.

    **Returned columns**

    - y: outcome
    - d: binary treatment (0/1)
    - x1..xk (or user-provided names)
    - m: true propensity P(T=1 | X) marginalized over U
    - m_obs: realized propensity P(T=1 | X, U)
    - tau_link: tau(X) on the structural (link) scale
    - g0: E[Y(0) | X] on the natural outcome scale marginalized over U
    - g1: E[Y(1) | X] on the natural outcome scale marginalized over U
    - cate: g1 - g0 (conditional average treatment effect on the natural outcome scale)

    Notes on effect scale:
      - For "continuous", `theta` (or tau(X)) is an additive mean difference, so `tau_link == cate`.
      - For "binary", tau acts on the *log-odds* scale. `cate` is reported as a risk difference.
      - For "poisson" and "gamma", tau acts on the *log-mean* scale. `cate` is reported on the mean scale.

    Parameters
    ----------
    theta : float, default=1.0
        Constant treatment effect used if `tau` is None.
    tau : callable, optional
        Function tau(X) -> array-like shape (n,) for heterogeneous effects.
    beta_y : array-like, optional
        Linear coefficients of confounders in the outcome baseline f_y(X).
    beta_d : array-like, optional
        Linear coefficients of confounders in the treatment score f_d(X).
    g_y : callable, optional
        Nonlinear/additive function g_y(X) -> (n,) added to the outcome baseline.
    g_d : callable, optional
        Nonlinear/additive function g_d(X) -> (n,) added to the treatment score.
    alpha_y : float, default=0.0
        Outcome intercept (natural scale for continuous; log-odds for binary; log-mean for Poisson/Gamma).
    alpha_d : float, default=0.0
        Treatment intercept (log-odds). If `target_d_rate` is set, `alpha_d` is auto-calibrated.
    sigma_y : float, default=1.0
        Std. dev. of the Gaussian noise for continuous outcomes.
    outcome_type : {"continuous", "binary", "poisson", "gamma", "tweedie"}, default="continuous"
        Outcome family and link as defined above.
    confounder_specs : list of dict, optional
        Schema for generating confounders. See `_gaussian_copula` for details.
    k : int, default=5
        Number of confounders when `confounder_specs` is None. Defaults to independent N(0,1).
    x_sampler : callable, optional
        Custom sampler (n, k, seed) -> X ndarray of shape (n,k). Each draw
        receives a fresh, reproducible seed independent of the structural noise.
    use_copula : bool, default=False
        If True and `confounder_specs` provided, use Gaussian copula for X.
    copula_corr : array-like, optional
        Correlation matrix for copula.
    target_d_rate : float, optional
        Target mean of P(D=1 | X) over the sampled covariates. Calibrating
        `alpha_d` integrates over the distribution of the latent confounder.
    u_strength_d : float, default=0.0
        Strength of the unobserved confounder U in treatment assignment.
    u_strength_y : float, default=0.0
        Strength of the unobserved confounder U in the outcome.
    propensity_sharpness : float, default=1.0
        Scales the X-driven treatment score to adjust positivity difficulty.
    seed : int, optional
        Random seed for reproducibility.

    Attributes
    ----------
    rng : numpy.random.Generator
        Internal RNG seeded from `seed`.

    Notes
    -----
    Oracle outputs are reported on the natural outcome scale:

    - ``m`` is the treatment propensity marginalized over latent noise.
    - ``g0`` and ``g1`` are mean potential outcomes on the observed outcome
      scale.
    - ``cate`` is always ``g1 - g0`` on that same natural scale, even when the
      structural treatment effect is specified on a link scale such as log-odds
      or log-mean.

    Examples
    --------
    >>> import numpy as np
    >>> gen = CausalDatasetGenerator(
    ...     theta=0.8,
    ...     beta_y=np.array([0.5, -0.2, 0.1]),
    ...     beta_d=np.array([0.8, 0.4, -0.3]),
    ...     target_d_rate=0.4,
    ...     outcome_type="continuous",
    ...     seed=123,
    ...     k=3,
    ... )
    >>> df = gen.generate(1000)
    >>> float(df["d"].mean()) > 0.0
    True
    >>> "cate" in df.columns
    True
    """
    # Core knobs
    theta: float = 1.0                            # constant treatment effect (ATE) if tau is None
    tau: Optional[Callable[[np.ndarray], np.ndarray]] = None  # heterogeneous effect tau(X) if provided

    # confounder -> outcome/treatment effects
    beta_y: Optional[np.ndarray] = None           # shape (k,)
    beta_d: Optional[np.ndarray] = None           # shape (k,)
    g_y: Optional[Callable[[np.ndarray], np.ndarray]] = None  # nonlinear baseline outcome f_y(X)
    g_d: Optional[Callable[[np.ndarray], np.ndarray]] = None  # nonlinear treatment score f_d(X)

    # Outcome/treatment intercepts and noise
    alpha_y: float = 0.0
    alpha_d: float = 0.0
    sigma_y: float = 1.0                          # used when outcome_type="continuous"
    outcome_type: str = "continuous"              # "continuous" | "binary" | "poisson" | "gamma" | "tweedie"

    # confounder generation
    confounder_specs: Optional[List[Dict[str, Any]]] = None   # list of {"name","dist",...}
    k: int = 5                                    # used if confounder_specs is None
    x_sampler: Optional[Callable[[int, int, int], np.ndarray]] = None  # custom sampler (n, k, seed)->X
    use_copula: bool = False                      # if True and confounder_specs provided, use Gaussian copula
    copula_corr: Optional[np.ndarray] = None      # correlation matrix for copula (shape dxd where d=len(specs))

    # Practical controls
    target_d_rate: Optional[float] = None         # e.g., 0.3 -> ~30% treated; solves for alpha_d
    u_strength_d: float = 0.0                     # unobserved confounder effect on treatment
    u_strength_y: float = 0.0                     # unobserved confounder effect on outcome
    propensity_sharpness: float = 1.0             # scales the X-driven treatment score to adjust positivity difficulty
    score_bounding: Optional[float] = None        # if set, applies c * tanh(score / c) to the treatment score to ensure overlap

    # Two-part / Tweedie-like knobs
    alpha_zi: float = -1.0
    beta_zi: Optional[np.ndarray] = None
    g_zi: Optional[Callable[[np.ndarray], np.ndarray]] = None
    u_strength_zi: float = 0.0
    tau_zi: Optional[Callable[[np.ndarray], np.ndarray]] = None  # optional effect on nonzero prob

    pos_dist: str = "gamma"          # "gamma" | "lognormal"
    gamma_shape: float = 2.0         # for gamma outcomes and tweedie positive part
    lognormal_sigma: float = 1.0     # for lognormal positive part

    include_oracle: bool = True                   # whether to include oracle ground-truth columns in generate()
    seed: Optional[int] = None

    # Internals (filled post-init)
    rng: np.random.Generator = field(init=False, repr=False)
    confounder_names_: List[str] = field(init=False, default_factory=list)

    def __post_init__(self):
        """Initialize RNG and validate configuration."""
        self._initialize_rng()
        if self.confounder_specs is not None:
            self.k = len(self.confounder_specs)

    def _treatment_score(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        score = _predictor(X, 0, self.beta_d, self.g_d, name="beta_d") * self.propensity_sharpness
        if self.score_bounding is not None:
            c = float(self.score_bounding)
            score = c * np.tanh(score / c)
        return score + self.u_strength_d * np.asarray(U, dtype=float)

    def _outcome_location(self, X: np.ndarray, D: np.ndarray, U: np.ndarray, tau_x: np.ndarray) -> np.ndarray:
        # The instrumental-variable generator also uses the binary location equation.
        baseline = _predictor(X, self.alpha_y, self.beta_y, self.g_y, name="beta_y")
        return baseline + self.u_strength_y * np.asarray(U) + np.asarray(D) * np.asarray(tau_x)

    def _calibrate_alpha_d(self, score: np.ndarray, target: float) -> float:
        """Match the mean propensity on the sampled X, integrating over independent U."""
        if not 0 < target < 1:
            raise ValueError("target_d_rate must be in (0, 1).")
        if not score.size or not np.all(np.isfinite(score)):
            raise ValueError("Calibration requires nonempty, finite treatment scores.")

        strength = self.u_strength_d
        if strength == 0:
            def mean_probability(intercept):
                return float(_sigmoid(score + intercept).mean())
        else:
            # Collapse constant scores, a common design for randomized benchmarks.
            values, counts = np.unique(score, return_counts=True)
            logits = np.column_stack((np.zeros_like(values), values))
            strengths = np.array([0.0, strength])

            def mean_probability(intercept):
                shifted = logits + np.array([0.0, intercept])
                probabilities = _marginal_probabilities(shifted, strengths)
                return float(np.average(probabilities[:, 1], weights=counts))

        # expit(t) <= exp(t) and 1 - expit(t) <= exp(-t). Taking the
        # normal moment gives bounds even for scores far from the origin.
        half_variance = 0.5 * strength**2
        lower = np.log(target) - half_variance - np.max(score)
        upper = -np.log1p(-target) + half_variance - np.min(score)
        return float(brentq(lambda a: mean_probability(a) - target, lower, upper))

    def _assignment_model(self, X, U):
        zero = np.zeros(len(X))
        score = self._treatment_score(X, zero)
        if self.target_d_rate is not None and U is not None:
            self.alpha_d = self._calibrate_alpha_d(score, self.target_d_rate)
        logits = np.column_stack((zero, self.alpha_d + score))
        return logits, np.array([0.0, self.u_strength_d])

    def _draw_multinomial(self, probabilities):
        return self.rng.binomial(1, probabilities[:, 1])

    def _arm_effects(self, X):
        # Binary tau replaces theta, including when both were provided.
        shift = self.theta if self.tau is None else self.tau(X)
        active = np.broadcast_to(np.asarray(shift, dtype=float).reshape(-1), (len(X),))
        return np.column_stack((np.zeros(len(X)), active))

    def _gate_links(self, X):
        if self._normalize_outcome_type(self.outcome_type) != "tweedie":
            return None
        baseline = _predictor(X, self.alpha_zi, self.beta_zi, self.g_zi, name="beta_zi")
        shift = 0.0 if self.tau_zi is None else np.asarray(self.tau_zi(X)).reshape(-1)
        return np.column_stack((baseline, baseline + shift))

    def _sample_two_part(self, location, gate):
        positive = self.rng.binomial(1, _sigmoid(gate), size=len(location))
        distribution = str(self.pos_dist).lower()
        if distribution == "gamma":
            amount = self._sample_outcome_from_link(location, "gamma")
        elif distribution == "lognormal":
            sigma = float(self.lognormal_sigma)
            log_mean = np.log(self._exp_link(location)) - 0.5 * sigma ** 2
            amount = self.rng.lognormal(log_mean, sigma, size=len(location))
        else:
            raise ValueError("pos_dist must be 'gamma' or 'lognormal'")
        return positive * amount

    def _treatment_columns(self, classes):
        return {"d": classes.astype(float)}

    def _add_oracle_columns(self, df, probabilities, observed_probabilities, effects, means):
        df["m"] = probabilities[:, 1]
        df["m_obs"] = observed_probabilities[:, 1]
        df["tau_link"] = effects[:, 1]
        df["g0"] = means[:, 0]
        df["g1"] = means[:, 1]
        df["cate"] = means[:, 1] - means[:, 0]

    def to_causal_data(self, n: int, confounders: Optional[Union[str, List[str]]] = None) -> CausalData:
        """
        Generate a dataset and convert it to a CausalData object.

        Parameters
        ----------
        n : int
            Number of samples to generate.
        confounders : str or list of str, optional
            List of confounder column names to include. If None, automatically detects numeric confounders.

        Returns
        -------
        CausalData
            A CausalData object containing the generated dataset.
        """
        df = self.generate(n)

        # Determine confounders to use
        exclude = {'y', 'd', 'm', 'm_obs', 'tau_link', 'g0', 'g1', 'cate', 'user_id'}
        if confounders is None:
            # Keep original column order; exclude outcome/treatment/ground-truth columns and non-numeric
            confounder_cols = [
                c for c in df.columns
                if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            ]
        elif isinstance(confounders, str):
            confounder_cols = [confounders]
        else:
            confounder_cols = [c for c in confounders if c in df.columns]

        user_id = "user_id" if "user_id" in df.columns else None
        return CausalData(df=df, treatment="d", outcome="y", confounders=confounder_cols, user_id=user_id)

    def oracle_nuisance(self, num_quad: int = 21):
        """
        Return nuisance functions (m(x), g0(x), g1(x)) compatible with IRM.

        Parameters
        ----------
        num_quad : int, default=21
            Starting quadrature order for marginalizing over U. The integrator
            refines this order and checks convergence for nonlinear links.

        Returns
        -------
        tuple of callables
            The propensity, control mean, and treated mean for one covariate row.
        """
        latent_gate = self._normalize_outcome_type(self.outcome_type) == "tweedie" and self.u_strength_zi != 0
        if self.u_strength_d != 0 and (self.u_strength_y != 0 or latent_gate):
            raise ValueError(
                "DML identification fails when U affects both T and Y. "
                "Use instruments (PLIV-DML) or set one of u_strength_* to 0."
            )

        def m_of_x(x_row):
            x = np.asarray(x_row, dtype=float).reshape(1, -1)
            logits, strengths = self._assignment_model(x, U=None)
            return float(_marginal_probabilities(logits, strengths, int(num_quad))[0, 1])

        def g_of_x_d(x_row, d):
            x = np.asarray(x_row, dtype=float).reshape(1, -1)
            links = self._outcome_links(x, self._arm_effects(x))
            means = self._mean_potential_outcomes(links, self._gate_links(x), int(num_quad))
            return float(means[0, d])

        return m_of_x, lambda x: g_of_x_d(x, 0), lambda x: g_of_x_d(x, 1)
