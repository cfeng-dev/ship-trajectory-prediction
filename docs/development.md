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

The recorded trajectories used in this thesis come from non-public research
data and are not tracked in Git. To make the predictors usable with shareable
data, the simulator generates synthetic ship trajectories as `time,x,y` CSVs
compatible with both Bayesian Predictor and IMM Predictor:

```bash
uv run ship-simulator
```

### 2. Bayesian Predictor

Use the graphical interface to run and inspect the Bayesian CTRV forecasting
model developed in this thesis with Sequential Monte Carlo (SMC), variational
inference (VI), or Markov chain Monte Carlo (MCMC):

```bash
uv run bayesian-predictor
```

### 3. IMM Predictor

The **Interacting Multiple Model (IMM)** combines linear Kalman filters for CV
and CA with an extended Kalman filter (EKF) for nonlinear CTRV motion. It
provides radar tracking and trajectory forecasts as the baseline for comparison
with the Bayesian CTRV model in this thesis:

```bash
uv run imm-predictor
```

Requires `external/IMM/br24_imm.py`, a local Python adaptation of the existing
MATLAB implementation provided by Prof. Reuter. The original MATLAB code was
not developed as part of this thesis. Both the reference and its Python
adaptation are kept in the Git-ignored `external/IMM/` directory.

### 4. Evaluation Viewer

Use the graphical interface to compare saved IMM and Bayesian CTRV evaluation
results at common forecast origins. It displays metric histories and matched
trajectory forecasts without fitting the models again; an observation CSV can
optionally provide the observed trajectory:

```bash
uv run evaluation-viewer
```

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
