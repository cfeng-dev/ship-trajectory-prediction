"""Fit descriptive error-growth laws from saved horizon-evaluation CSVs."""

from collections.abc import Sequence

from bayestraj.paths import project_path
from bayestraj.validation.growth_analysis import (
    BootstrapConfig,
    GrowthAnalysisResult,
    run_configured_analysis,
)
from bayestraj.validation.growth_fitting import GrowthFitConfig

INPUT_DIR = project_path("results/forecast_evaluation")
OUTPUT_DIR = project_path("results/error_growth_analysis")
FIGURE_DIR = project_path("figures/error_growth_analysis/error")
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
MAX_PLOTS = 10  # Maximum number of figure windows (1..10).
PLOT_RANGE_INDEX = None  # None: longest fit interval; 0: first configured interval.
SAVE_PLOTS = False  # Enable explicitly to write PNG files.
SAVE_CSV = True
PLOT_LANGUAGE = "de"


def main(argv: Sequence[str] | None = None) -> GrowthAnalysisResult:
    """Read saved forecasts once; numerical fits do not invoke motion inference."""
    try:
        return run_configured_analysis(
            argv=argv,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            figure_dir=FIGURE_DIR,
            metrics=METRICS,
            reference_exponents=REFERENCE_EXPONENTS,
            fit_config=FIT_CONFIG,
            horizon_ranges_seconds=HORIZON_RANGES_SECONDS,
            bootstrap=BOOTSTRAP,
            show_plots=SHOW_PLOTS,
            save_plots=SAVE_PLOTS,
            save_csv=SAVE_CSV,
            plot_language=PLOT_LANGUAGE,
            plot_types=PLOT_TYPES,
            max_plots=MAX_PLOTS,
            plot_range_index=PLOT_RANGE_INDEX,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
