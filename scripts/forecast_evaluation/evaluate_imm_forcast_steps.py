"""Stream IMM metrics for every configured forecast horizon."""

import bayestraj.validation.prediction_horizons as evaluation
from bayestraj.paths import project_path

DATA_FILE = project_path("data/processed/BR24_imm_tracked_trajectory.csv")
IMM_PYTHON = project_path("external/IMM/br24_imm.py")
OUTPUT_DIR = project_path("results/forecast_evaluation")  # One metric CSV per method.
PREDICTION_COUNTS = tuple(range(1, 101))  # Future positions; seconds are exported too.
MAX_WINDOWS = None
EXPORT_UNCERTAINTY = False  # Endpoint predictive position covariance and spread.
FORECAST_SEED = 42


def main(argv=None):
    """Update IMM once per origin and immediately save all horizon metrics."""
    return evaluation.run_imm_prediction_horizon_evaluation(
        data_file=DATA_FILE,
        imm_python=IMM_PYTHON,
        output_dir=OUTPUT_DIR,
        prediction_counts=PREDICTION_COUNTS,
        max_windows=MAX_WINDOWS,
        forecast_seed=FORECAST_SEED,
        compact=True,
        export_uncertainty=EXPORT_UNCERTAINTY,
        argv=argv,
    )


if __name__ == "__main__":
    main()
