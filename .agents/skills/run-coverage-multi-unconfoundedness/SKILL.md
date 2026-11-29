---
name: run-coverage-multi-unconfoundedness
description: Run the Causalis multi-treatment IRM coverage suite and report its result. Use when asked to "run coverage multi-unconfoundedness" or to check the same suite before a release.
---

# Run multi-unconfoundedness coverage

From the Causalis repository root, run the command in the multi-treatment IRM coverage section of `AGENTS.md`. Use the repo-local `.venv`, keep INFO logging enabled, and wait for pytest to exit.

Report one status based on the completed run.

- **PASS** when the full suite passes.
- **FAIL** when a test fails. Include the failing test and its assertion details.
- **BLOCKED** when the suite cannot complete because of the Python environment, dataset access or verification, or an interruption. Describe the blocker and label any partial results.

Include the pytest summary and elapsed time. Use the pytest logs to report 95% ATE and ATTE coverage counts and denominators for each Monte Carlo design and treatment-versus-control contrast. For each Hillstrom email campaign versus no email, report the median ATE, published ATE, absolute relative difference, and pass or fail status for the 10% agreement check.
