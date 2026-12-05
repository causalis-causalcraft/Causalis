"""Refutation diagnostics for IRM with binary or one-hot treatment.

After fitting, pass the same data and estimate to the diagnostic functions::

    estimate = IRM(data, store_diagnostics=True).fit().estimate(score="ATTE")
    overlap = run_overlap_diagnostics(data, estimate)
    balance = run_unconfoundedness_diagnostics(data, estimate)
    scores = run_score_diagnostics(data, estimate)

For one-hot assignments the reports retain the named comparisons against the
declared control. A sensitivity protocol evaluates each comparison separately
with pointwise intervals. Its overall decision requires every comparison to pass.

Use ``sensitivity_benchmark(estimate, data, features)`` to omit each feature
separately or ``sensitivity_benchmark_group(estimate, data, features)`` to omit
them together. The legacy one-hot call ``sensitivity_benchmark(estimate,
features)`` also omits those features together.
"""

from . import overlap, score, unconfoundedness
from .overlap import (
    plot_feature_importance,
    plot_m_overlap,
    plot_propensity_reliability,
    run_overlap_diagnostics,
)
from .overlap.overlap_plot import overlap_plot
from .score import plot_influence_instability, plot_residual_diagnostics, run_score_diagnostics
from .unconfoundedness import (
    compute_bias_aware_ci,
    get_sensitivity_summary,
    interpret_sensitivity_analysis,
    love_plot,
    run_sensitivity_protocol,
    run_unconfoundedness_diagnostics,
    sensitivity_analysis,
    sensitivity_benchmark,
    sensitivity_benchmark_group,
    validate_unconfoundedness_balance,
)

__all__ = ["overlap", "score", "unconfoundedness", "overlap_plot", *overlap.__all__, *score.__all__, *unconfoundedness.__all__]
