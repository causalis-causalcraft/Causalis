---
name: run-coverage-unconfoundedness
description: Run the Causalis binary-treatment IRM coverage suite and report its result. Use when asked to "run coverage unconfoundedness" or to check the same suite before a release.
---

# Run unconfoundedness coverage

From the Causalis repository root, run the command in the IRM coverage section of `AGENTS.md`. Use the repo-local `.venv` and keep INFO logging enabled. Wait for pytest to exit.

Report one status based on the completed run.

- **PASS** when the full suite passes.
- **FAIL** when a test fails. Include the failing test and its assertion details.
- **BLOCKED** when the suite cannot complete because of the Python environment, dataset access or verification, or an interruption. Describe the blocker and label any partial results.

Include the pytest summary and elapsed time. Report the 95% coverage counts and denominators for ATE and ATTE by simulation design. For 401(k) eligibility and Pennsylvania Bonus `0_vs_4`, report the median ATE, published estimate, absolute relative difference, and whether the estimate passed the ±10% check. Use the pytest logs for those numbers.
