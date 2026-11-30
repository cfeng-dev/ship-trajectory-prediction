"""Analyze saved Bayesian CTRV MCMC forecast error and uncertainty growth."""

from collections.abc import Sequence

from bayestraj.paths import project_path
from bayestraj.validation.growth_analysis import (
    GrowthAnalysisResult,
    run_configured_analysis,
)
from bayestraj.validation.growth_fitting import GrowthFitConfig

INPUT_DIR = project_path("results/forecast_evaluation")
ANALYZE_ERROR = True
ANALYZE_UNCERTAINTY = True
METRICS = ("ADE", "FDE", "RMSE")
HORIZON_RANGES_SECONDS = ((0, 30), (0, 60), (0, 120), (0, None))
FIT_OFFSET = True
SHOW_PLOTS = True
PLOT_LANGUAGE = "de"


def main(argv: Sequence[str] | None = None) -> dict[str, GrowthAnalysisResult]:
    """Analyze saved forecasts and display their error and uncertainty growth."""
    try:
        return run_configured_analysis(
            argv=argv,
            input_dir=INPUT_DIR,
            inference_method="mcmc",
            analyze_error=ANALYZE_ERROR,
            analyze_uncertainty=ANALYZE_UNCERTAINTY,
            metrics=METRICS,
            horizon_ranges_seconds=HORIZON_RANGES_SECONDS,
            fit_config=GrowthFitConfig(fit_offset=FIT_OFFSET),
            show_plots=SHOW_PLOTS,
            plot_language=PLOT_LANGUAGE,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
