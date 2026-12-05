# Codex Instructions

## Python Environment

Use the repo-local `.venv` entrypoint for all Python commands. It is a symlink to the Codex testing environment:

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python
```

This environment is expected to be Python 3.11 and must satisfy the project requirement in `pyproject.toml`:

```toml
requires-python = ">=3.10,<3.15"
```


## Testing

Run tests through the environment's Python module entrypoint:

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest
```

For focused checks, pass the test path or node id:

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest tests/path/to/test_file.py
```

If documentation build tests are unrelated to the current change, use:

```bash
SKIP_DOCS_BUILD=true /Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest
```

### IRM confidence interval coverage

When the user says `run coverage unconfoundedness`, follow the repository skill at
[`.agents/skills/run-coverage-unconfoundedness/SKILL.md`](.agents/skills/run-coverage-unconfoundedness/SKILL.md).

Run the binary-treatment IRM coverage and empirical ATE checks with live logs.

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest -v --log-cli-level=INFO tests/scenarios/unconfoundedness/test_irm_coverage.py
```

The suite includes `generate_obs_hte_26_rich` from `causalis/scenarios/unconfoundedness/dgp.py` and four
generators from `causalis/dgp/causaldata/coverage.py`. Import all five from `causalis.dgp.causaldata`.
The tests refit IRM and its nuisance models on independent draws and check the 95% intervals against
population ATE and ATTE. The four shared generators draw from a fixed synthetic customer population
with correlated demographics, activity, and spending. Their oracle effects are exact for that population.
The rich design fixes the treatment intercept and estimates its population effects from an independent
reference simulation.

The empirical checks fit IRM to the Pennsylvania Reemployment Bonus (groups 0 and 4) and 401(k)
eligibility datasets. Each compares the median ATE across five fixed five-fold splits (seeds 42–46)
with the corresponding published ATE in Panel A, five-fold Boosting, of Tables 1 and 2. Each
absolute relative difference must be at most 10%. [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097)

The public dataset loaders verify SHA-256 and use the dataset cache at
`$XDG_CACHE_HOME/causalis/datasets`, defaulting to `~/.cache/causalis/datasets`. The first
run with an empty cache needs network access to the pinned sources.

After pytest exits, report the run status and elapsed time, the Monte Carlo coverage counts by
design and estimand, and each empirical ATE beside its published reference, absolute relative
difference, and pass or fail status.

### Multi-treatment IRM coverage and empirical ATE

When the user says `run coverage multi-unconfoundedness`, follow the repository skill at
[`.agents/skills/run-coverage-multi-unconfoundedness/SKILL.md`](.agents/skills/run-coverage-multi-unconfoundedness/SKILL.md).

Run the multi-treatment IRM coverage and empirical ATE checks with live logs.

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pytest -v --log-cli-level=INFO tests/scenarios/multi_unconfoundedness/test_multi_irm_coverage.py
```

Import the four customer generators and `generate_multi_dml_cx_26` from `causalis.dgp.multicausaldata`.
The tests learn nuisance models on each draw and check pointwise 95% ATE and ATTE intervals for each
active arm versus its control. The four customer designs use exact effects for the shared synthetic
population. The CX design uses independent random streams and a separate population reference draw.

The empirical check fits IRM with one-hot CausalData to the randomized Hillstrom email experiment.
It compares the median ATE on two-week website visit probability across five fixed five-fold
splits (seeds 42–46) with the published visit-rate uplifts for men's and women's emails
versus no email. Each absolute relative difference must be at most 10%. The public loader
verifies SHA-256 and uses the same dataset cache as the binary suite. [Radcliffe (2008), Table 2](https://stochasticsolutions.com/pdf/HillstromChallenge.pdf)

After pytest exits, report the run status and elapsed time, Monte Carlo coverage counts by
design, contrast, and estimand, and each empirical ATE beside its published reference,
absolute relative difference, and pass or fail status.

## Environment Maintenance

If dependencies need to be refreshed, install from the current repo into the same environment:

```bash
/Users/ioann/PycharmProjects/Ckit/.venv/bin/python -m pip install -e ".[dev]"
```

Keep `.venv` as the single Codex-facing entrypoint, even if the backing interpreter is managed by conda.
