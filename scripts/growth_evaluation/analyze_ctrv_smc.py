"""Analyze saved Bayesian CTRV SMC forecast error and uncertainty growth."""

from collections.abc import Sequence

from bayestraj.paths import project_path
from bayestraj.validation.growth_analysis import (
    BootstrapConfig,
    GrowthAnalysisResult,
    run_configured_analysis,
)
from bayestraj.validation.growth_fitting import GrowthFitConfig

INPUT_DIR = project_path("results/forecast_evaluation")
UNCERTAINTY_INPUT_DIRS = (
    project_path("results/evaluation"),
)  # Saved covariance fallback.
OUTPUT_DIR = project_path("results/growth_evaluation")
FIGURE_DIR = project_path("figures/growth_evaluation")
INFERENCE_METHOD = "smc"
ANALYZE_ERROR = True
ANALYZE_UNCERTAINTY = True
METRICS = ("ADE", "FDE", "RMSE")  # RMSE is the existing prefix metric.
REFERENCE_EXPONENTS = (0.5, 1.0, 1.5, 2.0, 2.5)
FIT_OFFSET = True
HORIZON_RANGES_SECONDS = ((0, 30), (0, 60), (0, 120), (0, None))
FIT_CONFIG = GrowthFitConfig(
    fit_offset=FIT_OFFSET,
    exponent_bounds=(0.05, 4.0),
    scaling_bounds=(0.0, float("inf")),
    offset_bounds=(0.0, float("inf")),
    initial_exponent=1.0,
    max_nfev=10000,
    min_points=4,
)
BOOTSTRAP = BootstrapConfig(replicates=0, block_length_origins=None, seed=42)
SHOW_PLOTS = True
# Optional details: "empirical", "reference", "residuals", "log_log".
PLOT_TYPES = ("power_fit", "exponents")  # Fit and interval comparison per metric.
UNCERTAINTY_PLOT_TYPES = ("power_fit", "exponents", "uncertainty")
MAX_PLOTS = 10  # Shared maximum across both analyses (1..10).
PLOT_RANGE_INDEX = None  # None: longest fit interval; 0: first configured interval.
SAVE_PLOTS = False  # Enable explicitly to write PNG files.
SAVE_CSV = True
PLOT_LANGUAGE = "de"


def main(argv: Sequence[str] | None = None) -> dict[str, GrowthAnalysisResult]:
    """Read saved forecasts once and export both analyses under ctrv_smc/."""
    try:
        return run_configured_analysis(
            argv=argv,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            figure_dir=FIGURE_DIR,
            inference_method=INFERENCE_METHOD,
            analyze_error=ANALYZE_ERROR,
            analyze_uncertainty=ANALYZE_UNCERTAINTY,
            metrics=METRICS,
            reference_exponents=REFERENCE_EXPONENTS,
            fit_config=FIT_CONFIG,
            horizon_ranges_seconds=HORIZON_RANGES_SECONDS,
            bootstrap=BOOTSTRAP,
            show_plots=SHOW_PLOTS,
            save_plots=SAVE_PLOTS,
            save_csv=SAVE_CSV,
            plot_language=PLOT_LANGUAGE,
            uncertainty_input_dirs=UNCERTAINTY_INPUT_DIRS,
            plot_types=PLOT_TYPES,
            uncertainty_plot_types=UNCERTAINTY_PLOT_TYPES,
            max_plots=MAX_PLOTS,
            plot_range_index=PLOT_RANGE_INDEX,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
