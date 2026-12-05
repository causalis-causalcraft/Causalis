# Causalis Tests

This directory contains tests for the Causalis package. The tests are written using pytest and can be run individually or as a suite.

## Prerequisites

Before running the tests, make sure you have pytest installed:

```bash
pip install pytest
```

Alternatively, you can install all development dependencies:

```bash
pip install -e ".[dev]"
```

## Running Tests

### Running all tests

To run all tests:

```bash
python -m pytest
```

### Running specific tests

To run a specific test file:

```bash
python -m pytest tests/test_file_name.py
```

For example:

```bash
python -m pytest tests/data_contracts/test_rct_ancillary_no_leakage.py
```

To run a specific test function:

```bash
python -m pytest tests/test_file_name.py::test_function_name
```

For example:

```bash
python -m pytest tests/data_contracts/test_rct_ancillary_no_leakage.py::test_rct_ancillary_columns_do_not_depend_on_realized_y_when_seed_fixed
```

### Verbose output

For more detailed output, use the `-v` flag:

```bash
python -m pytest -v
```

### Skipping documentation build tests

The documentation build test can be skipped by setting the `SKIP_DOCS_BUILD` environment variable:

```bash
SKIP_DOCS_BUILD=true python -m pytest
```

### Binary-treatment IRM coverage and empirical ATE checks

In Codex, ask `run coverage unconfoundedness` or invoke `$run-coverage-unconfoundedness`
to run the suite and get a pass, fail, or blocked report.

Run the complete unconfoundedness test module with live coverage and benchmark logs.

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest -v --log-cli-level=INFO tests/scenarios/unconfoundedness/test_irm_coverage.py
```

The Monte Carlo tests refit IRM on independent synthetic samples and count how often
the 95% confidence intervals include the population ATE and ATTE.

The empirical tests use five-fold cross-fitting with seeds 42–46 and take the median
ATE across the five splits. Both use histogram gradient boosting for the outcome
models. The Pennsylvania experiment uses groups 0 and 4 and the treated share in
that sample as the assignment probability. The 401(k) eligibility analysis estimates
the propensity with histogram gradient boosting and drops observations outside
the 0.01–0.99 overlap interval.

Each empirical median must fall within 10% of the published reference ATE. The
references are the five-fold Boosting estimates in Panel A of Table 1 for Pennsylvania
(−0.077 log weeks) and Table 2 for 401(k) eligibility ($7,713). [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097)

The loaders use the verified cache at `$XDG_CACHE_HOME/causalis/datasets` or
`~/.cache/causalis/datasets` when `XDG_CACHE_HOME` is unset. On a cache miss, the loader
downloads from the pinned source and verifies SHA-256. A download or verification
error fails the corresponding empirical test.

The logs show synthetic coverage counts by design and estimand, split-level ATE
estimates and confidence intervals, and each empirical median, reference, and
relative difference. The pytest summary gives the overall result. The release
workflow requires this suite to pass before building distributions.

### Multi-treatment IRM coverage and empirical ATE check

In Codex, ask `run coverage multi-unconfoundedness` or invoke `$run-coverage-multi-unconfoundedness`.

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest -v --log-cli-level=INFO tests/scenarios/multi_unconfoundedness/test_multi_irm_coverage.py
```

The Monte Carlo tests count how often the pointwise 95% ATE and ATTE intervals
include the population effects for each active arm versus its control across five designs.
The one-hot generators are available from `causalis.scenarios.unconfoundedness.dgp`.
The suite passes their `CausalData` directly to `IRM` and uses the same contract for the empirical fit.

The empirical test uses all 64,000 customers in the randomized Hillstrom email experiment.
`causalis.datasets.load_hillstrom()` returns one-hot `CausalData` with the two-week site visit
indicator, both email arms and the no-email control, and pre-campaign covariates.
The test uses histogram gradient boosting for the outcome models and each training
fold's arm shares for the assignment probabilities. It takes the median ATE across five
fixed five-fold splits (seeds 42–46). Both medians must be within 10% of the published
visit-rate uplifts of +7.66 and +4.52 percentage points for men's and women's emails,
respectively. [Hillstrom (2008)](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), [Radcliffe (2008), Table 2](https://stochasticsolutions.com/pdf/HillstromChallenge.pdf)

The loader uses the same SHA-256-verified dataset cache described above and downloads
the CSV on a cache miss. Live logs report the synthetic coverage counts and empirical
ATEs, references, and relative differences by contrast.

## Test Files

- `test_causaldata_get_df.py`: Tests for the get_df method in causaldata class
- `test_ckit.py`: Tests for the causaldata class
- `tests/data/test_causal_dataset_generator.py`: Tests for the data generator functions
- `test_docs_build.py`: Tests for building documentation
- `test_installation.py`: Tests for package installation and imports
- `test_mde.py`: Tests for the calculate_mde function
- `test_ttest.py`: Tests for the ttest function

## Adding New Tests

When adding new tests, follow these guidelines:

1. Create a new test file or add to an existing one based on the functionality being tested
2. Use pytest fixtures for common setup
3. Write clear test functions with descriptive names
4. Add docstrings to explain the purpose of each test
5. Use assertions to verify expected behavior
