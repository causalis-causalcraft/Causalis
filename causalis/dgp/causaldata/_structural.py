"""Shared structural equations for binary and multi-arm causal data generators."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, List, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import erfcx, ndtr, roots_hermitenorm

from .sampling import _gaussian_copula, _independent_covariates, _sigmoid

_LOG_MEAN_LIMIT = 20.0


def _split_seeds(seed: int) -> tuple[int, int]:
    """Derive independent integer seeds for covariates and structural noise."""
    x, model = np.random.SeedSequence(seed).spawn(2)
    x_seed = int(x.generate_state(1, dtype=np.uint64)[0])
    model_seed = int(model.generate_state(1, dtype=np.uint64)[0])
    return x_seed, model_seed


def _predictor(
    X: np.ndarray,
    intercept: float,
    beta: np.ndarray | None,
    nonlinear: Callable[[np.ndarray], np.ndarray] | None,
    *,
    name: str,
) -> np.ndarray:
    """Evaluate one additive link-scale predictor at the observed covariates."""
    X = np.asarray(X, dtype=float)
    values = np.full(X.shape[0], float(intercept))
    if beta is not None:
        beta = np.asarray(beta, dtype=float).reshape(-1)
        if beta.size != X.shape[1]:
            raise ValueError(f"{name} shape {beta.shape} is incompatible with X shape {X.shape}")
        values += np.sum(X * beta, axis=1)
    if nonlinear is not None:
        values += np.asarray(nonlinear(X), dtype=float)
    return values


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Return class probabilities with arms in columns and observations in rows."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D array")
    if scores.shape[1] == 2:
        # A single log-odds contrast is sufficient for a two-arm design.
        contrast = scores[:, 1] - scores[:, 0]
        return np.column_stack((_sigmoid(-contrast), _sigmoid(contrast)))
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


@lru_cache(maxsize=16)
def _normal_quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = roots_hermitenorm(order)
    return nodes, weights / np.sqrt(2 * np.pi)


def _normal_expectation(function, order: int, breaks: tuple[np.ndarray, ...] = ()) -> np.ndarray:
    """Refine normal quadrature and adaptively integrate poorly resolved links."""
    def integrate(points):
        nodes, weights = _normal_quadrature(points)
        return sum(weight * function(node) for node, weight in zip(nodes, weights))

    estimate = integrate(order)
    if not breaks:
        refined = integrate(2 * order)
        if np.allclose(estimate, refined, rtol=1e-9, atol=1e-26):
            return refined
        estimate = refined

    # Scale components separately so a large mean cannot mask an error in a
    # different arm. The log link is bounded by exp(20), so both normal tails
    # outside 12 standard deviations contribute less than 2e-24 in total.
    scale = np.maximum(np.abs(estimate), 1e-18)

    left, right = -12.0, 12.0
    bounds = np.sort(np.clip(np.stack(breaks), left, right), axis=0) if breaks else ()
    intervals = list(zip([left, *bounds], [*bounds, right]))

    def weighted(t):
        total = 0.0
        for start, stop in intervals:
            width = stop - start
            u = start + width * t
            total = total + width * function(u) * np.exp(-0.5 * u**2)
        return total / (np.sqrt(2 * np.pi) * scale)

    result, error, info = quad_vec(
        weighted, 0.0, 1.0, norm="max", epsrel=1e-9, epsabs=1e-11,
        full_output=True,
    )
    if not info.success:
        raise ArithmeticError(f"Normal quadrature did not converge (scaled error {error:g}).")
    return result * scale


def _mean_clipped_exp(links: np.ndarray, strength: float) -> np.ndarray:
    """Exact E[exp(clip(link + strength * U, -limit, limit))] for standard normal U."""
    sd = abs(strength)
    limit = _LOG_MEAN_LIMIT
    if sd == 0:
        return np.exp(np.clip(links, -limit, limit))

    lower = (-limit - links) / sd
    upper = (limit - links) / sd
    tails = np.exp(-limit) * ndtr(lower) + np.exp(limit) * ndtr(-upper)

    # Completing the square shifts the standard-normal bounds by -sd.
    # In the far left tail the lognormal prefactor can overflow even though
    # the clipped mean is bounded. Combine the factors using scaled erfc.
    middle = np.empty_like(links, dtype=float)
    left = upper <= sd
    def tilted_tail(z, boundary):
        return 0.5 * np.exp(boundary - 0.5 * z**2) * erfcx((sd - z) / np.sqrt(2))

    middle[left] = tilted_tail(upper[left], limit) - tilted_tail(lower[left], -limit)
    lo, hi = lower[~left] - sd, upper[~left] - sd
    mass = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    middle[~left] = np.exp(links[~left] + 0.5 * sd**2) * mass
    return tails + middle


def _marginal_probabilities(logits: np.ndarray, strengths: np.ndarray, num_quad: int = 21) -> np.ndarray:
    # A common latent shift to every logit cancels under softmax.
    if np.all(strengths == strengths[0]):
        return _softmax(logits)
    return _normal_expectation(lambda u: _softmax(logits + strengths * u), num_quad)


class _StructuralGenerator:
    """Simulate an arm-indexed assignment and potential-outcome model.

    For covariates X and latent U ~ N(0, 1), each arm a has an assignment
    logit s_a(X) + b_a U and an outcome link h(X) + t_a(X) + c U. A softmax
    of the logits gives the conditional assignment probabilities. The observed
    outcome is sampled from the family for the assigned arm.

    Marginalizing those probabilities gives m_a(X). Marginalizing each
    natural-scale potential mean gives g_a(X), with CATE equal to g_a - g_0.
    The two-part family includes the probability of a positive outcome inside
    this same expectation. The public generators map their parameters and
    output columns onto these arm-indexed arrays and supply the assignment draw.
    """

    __slots__ = ("_sampler_seeds",)

    def _initialize_rng(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self._sampler_seeds = None

    def _next_sampler_seed(self) -> int:
        if self._sampler_seeds is None:
            seed = self.seed
            if isinstance(seed, (np.random.Generator, np.random.BitGenerator)):
                seed = self.rng.bit_generator.random_raw()
            self._sampler_seeds = (
                seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            )
        child = self._sampler_seeds.spawn(1)[0]
        return int(child.generate_state(1, dtype=np.uint64)[0])

    def _sample_X(self, n: int) -> Tuple[np.ndarray, List[str]]:
        if self.x_sampler is not None:
            X = self.x_sampler(n, self.k, self._next_sampler_seed())
            if self.confounder_specs is not None:
                names = [spec.get("name", f"x{i+1}") for i, spec in enumerate(self.confounder_specs)]
            else:
                names = [f"x{i+1}" for i in range(self.k)]
            return X, names

        if self.confounder_specs is None:
            X = self.rng.normal(size=(n, self.k))
            names = [f"x{i+1}" for i in range(self.k)]
            return X, names

        if self.use_copula:
            X, names = _gaussian_copula(self.rng, n, self.confounder_specs, self.copula_corr)
        else:
            X, names = _independent_covariates(self.rng, n, self.confounder_specs)
        self.k = X.shape[1]
        return X, names

    @staticmethod
    def _normalize_outcome_type(outcome_type: str) -> str:
        # Support the common alias used in some older call sites.
        ttype = str(outcome_type).lower()
        if ttype == "normal":
            return "continuous"
        return ttype

    @staticmethod
    def _exp_link(link: np.ndarray) -> np.ndarray:
        # Clip link values to keep exp(.) numerically stable.
        return np.exp(np.clip(np.asarray(link, dtype=float), -_LOG_MEAN_LIMIT, _LOG_MEAN_LIMIT))

    @staticmethod
    def _require_supported_outcome_type(ttype: str) -> None:
        if ttype not in {"continuous", "binary", "poisson", "gamma"}:
            raise ValueError("outcome_type must be 'continuous', 'binary', 'poisson', or 'gamma'")

    def _natural_scale_from_link(self, link: np.ndarray, ttype: str) -> np.ndarray:
        self._require_supported_outcome_type(ttype)
        link = np.asarray(link, dtype=float)
        # Oracle potential outcomes are stored on the natural outcome scale.
        if ttype == "continuous":
            return link
        if ttype == "binary":
            return _sigmoid(link)
        return self._exp_link(link)

    def _sample_outcome_from_link(self, link: np.ndarray, ttype: str) -> np.ndarray:
        mean = self._natural_scale_from_link(link, ttype).reshape(-1)
        if ttype == "continuous":
            return mean + self.rng.normal(0, self.sigma_y, size=mean.size)
        if ttype == "binary":
            return self.rng.binomial(1, mean).astype(float)
        if ttype == "poisson":
            return self.rng.poisson(mean).astype(float)
        shape = float(self.gamma_shape)
        if shape <= 0:
            raise ValueError("gamma_shape must be > 0 for gamma outcomes")
        return self.rng.gamma(shape, mean / shape, size=mean.size)

    def _outcome_links(self, X, effects):
        baseline = _predictor(X, self.alpha_y, self.beta_y, self.g_y, name="beta_y")
        return baseline[:, None] + effects

    def _gate_links(self, X):
        """Two-part models supply additional logits for a strictly positive outcome."""
        return None

    def _mean_potential_outcomes(self, links, gates, num_quad=21):
        """Evaluate E[Y(a) | X] for all arms, integrating the same U in both parts."""
        family = self._normalize_outcome_type(self.outcome_type)
        if gates is not None:
            if self.u_strength_zi == 0:
                return _sigmoid(gates) * _mean_clipped_exp(links, self.u_strength_y)

            def conditional_mean(u):
                positive_probability = _sigmoid(gates + self.u_strength_zi * u)
                positive_mean = self._exp_link(links + self.u_strength_y * u)
                return positive_probability * positive_mean

            # Align each row's clipping points and gate transition before
            # integrating, even when distinct links place them far apart.
            breaks = (-gates / self.u_strength_zi,)
            if self.u_strength_y:
                breaks += (
                    (-_LOG_MEAN_LIMIT - links) / self.u_strength_y,
                    (_LOG_MEAN_LIMIT - links) / self.u_strength_y,
                )
            return _normal_expectation(conditional_mean, num_quad, breaks)

        if family == "continuous" or self.u_strength_y == 0.0:
            return self._natural_scale_from_link(links, family)
        if family in {"poisson", "gamma"}:
            return _mean_clipped_exp(links, self.u_strength_y)
        return _normal_expectation(
            lambda u: self._natural_scale_from_link(links + self.u_strength_y * u, family),
            num_quad,
        )

    def _population_oracle(self, X):
        """Return marginal probabilities and potential means at the current intercepts.

        Each column corresponds to an arm (control first). Evaluating a fixed
        reference population uses the latest calibration, when available, and
        does not consume random numbers.
        """
        X = np.asarray(X, dtype=float)
        logits, strengths = self._assignment_model(X, U=None)
        links = self._outcome_links(X, self._arm_effects(X))
        return (
            _marginal_probabilities(logits, strengths),
            self._mean_potential_outcomes(links, self._gate_links(X)),
        )

    def generate(self, n: int, U: np.ndarray | None = None) -> pd.DataFrame:
        """Draw n observations, optionally supplying the realized latent confounder U."""
        X, names = self._sample_X(n)
        self.confounder_names_ = names
        if U is None:
            U = self.rng.normal(size=n)
        U = np.broadcast_to(np.asarray(U, dtype=float).reshape(-1), (n,))

        logits, strengths = self._assignment_model(X, U)
        latent_assignment = np.any(strengths != strengths[0])
        observed_logits = logits + U[:, None] * strengths if latent_assignment else logits
        observed_probabilities = _softmax(observed_logits)
        classes = self._draw_multinomial(observed_probabilities)

        effects = self._arm_effects(X)
        links = self._outcome_links(X, effects)
        gates = self._gate_links(X)
        index = np.arange(n), classes
        location = links[index] + self.u_strength_y * U
        if gates is None:
            family = self._normalize_outcome_type(self.outcome_type)
            y = self._sample_outcome_from_link(location, family)
        else:
            y = self._sample_two_part(location, gates[index] + self.u_strength_zi * U)

        df = pd.DataFrame({"y": y, **self._treatment_columns(classes)})
        for j, name in enumerate(names):
            df[name] = X[:, j]
        if self.include_oracle:
            probabilities = observed_probabilities
            if latent_assignment:
                probabilities = _marginal_probabilities(logits, strengths)
            means = self._mean_potential_outcomes(links, gates)
            self._add_oracle_columns(df, probabilities, observed_probabilities, effects, means)
        return df
