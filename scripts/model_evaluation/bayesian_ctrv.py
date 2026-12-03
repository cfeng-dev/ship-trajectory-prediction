"""Evaluate Bayesian CTRV mean forecasts across rolling windows."""

import bayestraj.forecasting.bayesian_ctrv as ctrv_config
import bayestraj.models.bayesian_ctrv as bayesian_model
import bayestraj.validation.bayesian_ctrv_evaluation as evaluation
from bayestraj.paths import project_path

DATA_FILE = project_path("data/processed/BR24_imm_tracked_trajectory.csv")
OUTPUT_DIR = project_path("results/model_evaluation")

EXPERIMENT = ctrv_config.RollingExperimentConfig(
    observation_count=7,  # Maximum VI/MCMC window size; ignored by SMC.
    prediction_count=3,  # Future positions per forecast.
    position_noise_std_m=0.0,  # Added noise std. [m]; 0 = off.
    position_noise_seed=2026,  # Reproducible added noise.
    inference_method="smc",  # Online: "smc". Batch: "vi", "mcmc".
    inference_seed=42,  # Reproducible inference.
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
MAX_WINDOWS = None
SHOW_PLOTS = False  # Show evaluation plots after exporting the CSV.


def main(argv=None):
    """Run rolling evaluation using this script's header settings."""
    return evaluation.run_evaluation(
        data_file=DATA_FILE,
        output_dir=OUTPUT_DIR,
        experiment=EXPERIMENT,
        priors=PRIORS,
        max_windows=MAX_WINDOWS,
        show_rolling_diagnostics_plot=SHOW_PLOTS,
        description=__doc__,
        argv=argv,
    )


if __name__ == "__main__":
    main()
