"""Evaluate fused IMM mean forecasts across rolling windows."""

import bayestraj.validation.imm_workflow as evaluation
from bayestraj.paths import project_path

IMM_PYTHON = project_path("external/IMM/br24_imm.py")
DATA_FILE = project_path("data/processed/BR24_imm_tracked_trajectory.csv")
OUTPUT_DIR = project_path("results/model_evaluation")

# Match scripts/model_evaluation/bayesian_ctrv.py for a direct comparison.
PREDICTION_COUNT = 3
MAX_WINDOWS = None
SHOW_PLOTS = False  # Show evaluation plots after exporting the CSV.


def main(argv=None):
    """Run rolling evaluation using this script's header settings."""
    return evaluation.run_evaluation(
        data_file=DATA_FILE,
        imm_python=IMM_PYTHON,
        output_dir=OUTPUT_DIR,
        prediction_count=PREDICTION_COUNT,
        max_windows=MAX_WINDOWS,
        show_rolling_diagnostics_plot=SHOW_PLOTS,
        description=__doc__,
        argv=argv,
    )


if __name__ == "__main__":
    main()
