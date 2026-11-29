"""Stream Bayesian CTRV MCMC metrics for every configured forecast horizon."""

import bayestraj.forecasting.bayesian_ctrv as ctrv_config
import bayestraj.models.bayesian_ctrv as bayesian_model
import bayestraj.validation.prediction_horizons as evaluation
from bayestraj.paths import project_path

DATA_FILE = project_path("data/processed/BR24_imm_tracked_trajectory.csv")
OUTPUT_DIR = project_path("results/forecast_evaluation")  # One metric CSV per method.
PREDICTION_COUNTS = tuple(range(1, 101))  # Future positions; seconds are exported too.
MAX_WINDOWS = None
EXPORT_UNCERTAINTY = False  # Endpoint predictive position covariance and spread.

EXPERIMENT = ctrv_config.RollingExperimentConfig(
    observation_count=7,  # Fixed MCMC observation window throughout the comparison.
    prediction_count=max(PREDICTION_COUNTS),
    position_noise_std_m=0.0,
    position_noise_seed=2026,
    stride=1,
    inference_method="mcmc",
    inference_seed=42,
)
PRIORS = bayesian_model.BayesianCTRVPriors(
    speed_prior_upper_mps=10.0,
    speed_prior_tail_probability=0.05,
    turn_rate_prior_abs_rate_deg_s=10.0,
    turn_rate_prior_tail_probability=0.05,
    sigma_position_observation_prior_upper_m=20.0,
    sigma_position_observation_prior_tail_probability=0.05,
    sigma_speed_process_prior_upper_mps=2.0,
    sigma_speed_process_prior_tail_probability=0.05,
    sigma_turn_rate_process_prior_upper_deg_s=2.0,
    sigma_turn_rate_process_prior_tail_probability=0.05,
)


def main(argv=None):
    """Fit each origin once and immediately save all horizon metrics."""
    return evaluation.run_prediction_horizon_evaluation(
        data_file=DATA_FILE,
        output_dir=OUTPUT_DIR,
        prediction_counts=PREDICTION_COUNTS,
        experiment=EXPERIMENT,
        priors=PRIORS,
        max_windows=MAX_WINDOWS,
        compact=True,
        export_uncertainty=EXPORT_UNCERTAINTY,
        argv=argv,
    )


if __name__ == "__main__":
    main()
