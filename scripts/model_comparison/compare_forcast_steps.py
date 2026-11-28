"""Compare compact horizon-metric CSVs, or legacy forecast_step_* exports."""

import bayestraj.validation.prediction_horizons as comparison
from bayestraj.paths import project_path

INPUT_DIR = project_path("results/forecast_evaluation")
SHOW_POINTS = False
SHOW_SUMMARY_TABLE = False  # Show metric diagrams without comparison tables.
HORIZON_X_AXIS = "seconds"  # "steps" or "seconds" (mean duration per H).
METRIC_Y_SCALE = "linear"  # "linear" or "symlog".
PLOT_LANGUAGE = "de"  # "de" or "en".


def main():
    """Create forecast_steps_summary.csv and plots without running inference."""
    try:
        return comparison.run_prediction_horizon_comparison(
            INPUT_DIR,
            show_points=SHOW_POINTS,
            show_summary_table=SHOW_SUMMARY_TABLE,
            horizon_x_axis=HORIZON_X_AXIS,
            metric_y_scale=METRIC_Y_SCALE,
            plot_language=PLOT_LANGUAGE,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
