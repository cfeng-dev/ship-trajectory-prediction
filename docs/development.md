# Development Guide

## Managing Dependencies

Dependencies are defined in `pyproject.toml`, while `uv.lock` stores the exact
resolved versions.

Install the existing locked environment without changing `uv.lock`:

```bash
uv sync --locked
```

After changing dependencies in `pyproject.toml`, update the lockfile and
environment with:

```bash
uv lock
uv sync
```

Commit `pyproject.toml` and `uv.lock` together.

## Command-Line Tools

Synchronize the project environment before running the tools:

```bash
uv sync --locked
```

### 1. Ship Simulator

Use the interactive simulator to export one `time,x,y` CSV per simulation run,
with samples every 2 simulated seconds and local positions in meters, ready for
Bayesian Predictor. The simulation itself advances in 0.05-second steps.
Repeated saves continue the current file; after Reset, choose a new filename.
Use **Settings → Movement Parameters...** before starting or after Reset to
adjust speed and turn limits. The display uses local meters or kilometers.
Run it from the project root:

```bash
uv run ship-simulator
```

### 2. Bayesian Predictor

Inspect the ship's trajectory and Bayesian CTRV posterior updates in one desktop
window. Run from the project root after synchronizing the environment:

```bash
uv run bayesian-predictor
```

Use **Language → English / Deutsch** to switch the interface and plot
labels without restarting analysis. English is selected at startup.

The built-in **Help** window describes the controls, settings, and keyboard
shortcuts. SMC updates online. VI and MCMC repeatedly fit the latest observations
within the configured window. For raw BR24 input, these windows count radar
cycles, including cycles without an accepted detection. Each method associates
raw detections using its own predicted state. Ground truth is reserved for evaluation.

### 3. IMM Predictor

Inspect BR24 radar tracking and trajectory forecasts from the CV/CTRV/CA IMM:

```bash
uv run imm-predictor
```

The built-in **Help** window describes analysis setup, plot options, and
keyboard shortcuts. The optional local IMM implementation at
`external/IMM/br24_imm.py` and a BR24 tracking CSV are required for analysis.

## Forecast-Horizon Evaluation

The four entrypoints in `scripts/forecast_evaluation/` evaluate H = 1 through
100 by default. H counts future positions, not seconds. Each forecast origin is
fitted or updated once, followed by a forecast up to the longest requested H.
The scripts compute cumulative metrics for its shorter prefixes and flush them
to CSV before advancing to the next origin. Only origins with a complete longest
forecast are evaluated, so every H uses the same cohort.

Run the methods separately, for example:

```bash
uv run python scripts/forecast_evaluation/evaluate_vi_forcast_steps.py
uv run python scripts/forecast_evaluation/evaluate_mcmc_forcast_steps.py
uv run python scripts/forecast_evaluation/evaluate_smc_forcast_steps.py
uv run python scripts/forecast_evaluation/evaluate_imm_forcast_steps.py
uv run python scripts/model_comparison/compare_forcast_steps.py
```

Results are stored directly in `results/forecast_evaluation/`: `imm.csv`,
`bayesian_ctrv_smc.csv`, `bayesian_ctrv_vi_07.csv`, and
`bayesian_ctrv_mcmc_07.csv`. VI and MCMC use T = 7 by default; the shared source
and Predictor window defaults also use 7. Header settings and CLI overrides
remain available.

Each CSV has one row per forecast origin and H, including `horizon_steps`, the
actual elapsed `horizon_seconds`, ADE/FDE/RMSE, Gaussian and optional Student-t
scores, per-position 50%/90% coverage fractions, and fit diagnostics. Runtime
refers to fitting/updating plus the longest forecast and is repeated across H;
it must not be summed across those repeated rows. Settings, completed-origin
counts, input hashes and completion status are recorded in
`forecast_steps_metadata.json`. Completed batches remain available if a later
fit fails; rerunning an entrypoint starts a new evaluation rather than resuming.

The comparison script creates `forecast_steps_summary.csv` and plots from these
metrics, including mean/minimum/maximum elapsed seconds per H. It still supports
legacy `forecast_step_*` folders when no compact CSVs are present. Other model
evaluation scripts retain their detailed forecast CSV format.

## Code Quality and Tests

GitHub Actions runs the tests on Python 3.10, 3.12, and 3.14 for every push and
pull request. Run the checks locally from the project root with:

```bash
uv run pytest
```

To apply Ruff formatting automatically:

```bash
uv run ruff format .
```
