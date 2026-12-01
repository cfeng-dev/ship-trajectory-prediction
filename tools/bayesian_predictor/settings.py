"""Form defaults and validation, independent of Tk and inference execution."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from bayestraj.inference.configuration import (
    create_default_ctrv_smc_config,
    create_default_mcmc_config,
    create_default_vi_config,
)
from bayestraj.models.bayesian_ctrv import MIN_OBSERVATION_COUNT, BayesianCTRVPriors
from bayestraj.paths import project_path

from .dashboard import (
    COORDINATE_DISPLAY_MODES as _COORDINATE_DISPLAY_MODES,
)
from .dashboard import (
    DEFAULT_BATCH_OBSERVATION_COUNT,
    DEFAULT_METRIC_WINDOW_WIDTH,
    DEFAULT_PREDICTION_COUNT,
    DEFAULT_PREDICTION_SAMPLE_COUNT,
    METRIC_CURVES,
    METRIC_DISPLAY_FIELDS,
    PosteriorDashboardConfig,
    normalize_coordinate_display_mode,
    normalize_prediction_region_style,
)
from .dashboard import (
    PREDICTION_REGION_STYLE_DISPLAY_LABELS as _PREDICTION_REGION_STYLE_DISPLAY_LABELS,
)
from .dashboard import (
    PREDICTION_REGION_STYLE_DISPLAY_OPTIONS as _PREDICTION_REGION_STYLE_DISPLAY_OPTIONS,
)
from .localization import translate
from .session import AnalysisSettings

COORDINATE_DISPLAY_MODES = _COORDINATE_DISPLAY_MODES
PREDICTION_REGION_STYLE_DISPLAY_LABELS = _PREDICTION_REGION_STYLE_DISPLAY_LABELS
PREDICTION_REGION_STYLE_DISPLAY_OPTIONS = _PREDICTION_REGION_STYLE_DISPLAY_OPTIONS

METHODS = ("smc", "vi", "mcmc")
METHOD_DISPLAY_LABELS = {
    "smc": "SMC – Sequential Monte Carlo",
    "vi": "VI – Variational inference",
    "mcmc": "MCMC – Markov chain Monte Carlo",
}
METHOD_DISPLAY_OPTIONS = tuple(METHOD_DISPLAY_LABELS[method] for method in METHODS)
METHOD_DISPLAY_TO_VALUE = {
    label: method for method, label in METHOD_DISPLAY_LABELS.items()
}
MAIN_DATA_FIELDS = (
    "data_file",
    "inference_method",
)
DATA_OPTION_FIELDS = (
    "start_index",
    "observation_interval_seconds",
    "maximum_observation_count",
    "batch_observation_count",
    "position_noise_std_m",
    "position_noise_seed",
    "prediction_count",
    "prediction_sample_count",
    "inference_seed",
)
DISPLAY_OPTION_FIELDS = (
    "show_legend",
    "show_reference_trajectory",
    "show_reference_points",
    "show_observed_trajectory",
    "show_current_position",
    "show_sample_trajectories",
    "connect_sample_trajectories",
    "show_median_forecast",
    "show_mean_forecast",
    "show_forecast_points",
    "show_prediction_region_50",
    "show_prediction_region_90",
    "show_prediction_region_99",
    "follow_metric_time",
) + METRIC_DISPLAY_FIELDS
PLOT_DISPLAY_FIELDS = DISPLAY_OPTION_FIELDS + (
    "prediction_region_style",
    "follow_ship_view_span_m",
    "metric_window_width",
    "playback_interval_seconds",
)
LABELS = {
    "coordinate_display_mode": "Coordinate display",
    "prediction_count": "Forecast steps (0 = off)",
    "prediction_sample_count": "Future trajectories (0 = off)",
    "data_file": "CSV file",
    "inference_method": "Inference method",
    "start_index": "Start index (from 0)",
    "observation_interval_seconds": "Observation interval [s] (empty = original)",
    "maximum_observation_count": "Maximum observations (empty = all)",
    "batch_observation_count": "Observation window size T (MCMC / VI)",
    "position_noise_std_m": "Additional position noise [m]",
    "position_noise_seed": "Position-noise seed",
    "inference_seed": "Inference seed",
    "playback_interval_seconds": "Playback interval [s]",
    "show_legend": "Show legend",
    "show_reference_trajectory": "Show reference trajectory",
    "show_reference_points": "Show reference points",
    "show_observed_trajectory": "Show observations through N",
    "show_current_position": "Show current position",
    "show_sample_trajectories": "Show possible future trajectories",
    "connect_sample_trajectories": "Connect samples to current position",
    "show_median_forecast": "Show forecast (median)",
    "show_mean_forecast": "Show forecast (mean)",
    "show_forecast_points": "Show forecast points",
    "show_prediction_region_50": "Show 50% posterior-predictive region",
    "show_prediction_region_90": "Show 90% posterior-predictive region",
    "show_prediction_region_99": "Show 99% posterior-predictive region",
    "prediction_region_style": "Prediction uncertainty",
    "follow_ship_view_span_m": "Follow-ship view span [m]",
    "follow_metric_time": "Follow metric time",
    "metric_window_width": "Window width [s / observations]",
    **{field: label for field, (_, label, _) in METRIC_CURVES.items()},
    "speed_prior_upper_mps": "Speed: upper threshold [m/s]",
    "speed_prior_tail_probability": "Speed: tail probability",
    "turn_rate_prior_abs_rate_deg_s": "Turn rate: threshold [°/s]",
    "turn_rate_prior_tail_probability": "Turn rate: tail probability",
    "sigma_position_observation_prior_upper_m": "Additional noise: threshold [m]",
    "sigma_position_observation_prior_tail_probability": "Additional noise: tail probability",
    "sigma_speed_process_prior_upper_mps": "Speed process: threshold [m/s]",
    "sigma_speed_process_prior_tail_probability": "Speed process: tail probability",
    "sigma_turn_rate_process_prior_upper_deg_s": "Turn-rate process: threshold [°/s]",
    "sigma_turn_rate_process_prior_tail_probability": "Turn-rate process: tail probability",
    "particle_count": "Particle count",
    "posterior_draw_count": "Posterior draws",
    "resample_ess_fraction": "Resampling: ESS fraction",
    "rejuvenation_scale": "Rejuvenation scale",
    "require_converged": "Require VI convergence",
    "algorithm": "VI algorithm",
    "iter": "Maximum VI iterations",
    "grad_samples": "Gradient samples",
    "elbo_samples": "ELBO samples",
    "eta": "VI learning rate",
    "adapt_iter": "VI adaptation iterations",
    "tol_rel_obj": "Relative ELBO tolerance",
    "eval_elbo": "ELBO evaluation interval",
    "draws": "Posterior draws",
    "show_console": "Show CmdStan console",
}


def normalize_inference_method(value):
    """Convert a friendly method label back to its internal identifier."""
    value = translate(str(value).strip(), "en")
    return METHOD_DISPLAY_TO_VALUE.get(value, value)


@dataclass(frozen=True)
class ExplorerSettings:
    """Analysis snapshot and independent presentation preferences."""

    analysis: AnalysisSettings
    playback_interval_ms: int
    coordinate_display_mode: str
    show_legend: bool
    show_reference_trajectory: bool
    show_observed_trajectory: bool
    show_current_position: bool
    show_sample_trajectories: bool
    connect_sample_trajectories: bool
    show_median_forecast: bool
    show_mean_forecast: bool
    show_prediction_region_50: bool
    show_prediction_region_90: bool
    prediction_region_style: str
    follow_ship_view_span_m: float
    show_reference_points: bool = False
    show_forecast_points: bool = True
    show_prediction_region_99: bool = False
    show_metric_ade: bool = True
    show_metric_rmse: bool = True
    show_metric_fde: bool = True
    show_metric_energy_score: bool = True
    show_metric_nlpd: bool = True
    show_metric_student_t_nlpd: bool = True
    follow_metric_time: bool = False
    metric_window_width: float = DEFAULT_METRIC_WINDOW_WIDTH


def _defaults():
    vi_defaults = create_default_vi_config()
    return {
        "data": {
            "data_file": str(
                project_path("data/processed/BR24_imm_tracked_trajectory.csv")
            ),
            "inference_method": "smc",
            "start_index": 0,
            "observation_interval_seconds": None,
            "maximum_observation_count": "",
            "batch_observation_count": DEFAULT_BATCH_OBSERVATION_COUNT,
            "prediction_count": DEFAULT_PREDICTION_COUNT,
            "prediction_sample_count": DEFAULT_PREDICTION_SAMPLE_COUNT,
            "position_noise_std_m": 0.0,
            "position_noise_seed": 2026,
            "inference_seed": 42,
            "playback_interval_seconds": 1.0,
            "coordinate_display_mode": "m",
            "show_legend": True,
            "show_reference_trajectory": True,
            "show_reference_points": False,
            "show_observed_trajectory": True,
            "show_current_position": True,
            "show_sample_trajectories": True,
            "connect_sample_trajectories": False,
            "show_median_forecast": False,
            "show_mean_forecast": True,
            "show_forecast_points": True,
            "show_prediction_region_50": True,
            "show_prediction_region_90": True,
            "show_prediction_region_99": False,
            "prediction_region_style": "density_regions",
            "follow_ship_view_span_m": 100.0,
            "follow_metric_time": False,
            "metric_window_width": DEFAULT_METRIC_WINDOW_WIDTH,
            **dict.fromkeys(METRIC_DISPLAY_FIELDS, True),
        },
        "priors": asdict(BayesianCTRVPriors()),
        "smc": asdict(create_default_ctrv_smc_config()),
        "vi": vi_defaults,
        "mcmc": create_default_mcmc_config(),
    }


def default_form_values():
    """Return independent strings/booleans suitable for editable Tk variables."""
    return {
        group: {
            key: value
            if isinstance(value, bool)
            else ""
            if value is None
            else str(value)
            for key, value in fields.items()
        }
        for group, fields in _defaults().items()
    }


def _parse_group(values, defaults):
    parsed = {}
    for key, default in defaults.items():
        value = values.get(key, default)
        try:
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError("expected a boolean")
            elif isinstance(default, int):
                value = int(str(value).strip())
            elif isinstance(default, float):
                value = float(value)
                if not isfinite(value):
                    raise ValueError("expected a finite number")
            elif default is None:
                value = str(value).strip()
                value = None if not value else float(value)
                if value is not None and not isfinite(value):
                    raise ValueError("expected a finite number")
            else:
                value = str(value).strip()
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid value for {LABELS.get(key, key)}.") from error
        parsed[key] = value
    return parsed


def _minimum(fields, key, minimum):
    if fields[key] < minimum:
        raise ValueError(f"{LABELS.get(key, key)} must be at least {minimum}.")


def _validate_batch(method, fields):
    if method == "vi":
        if fields["algorithm"] not in ("meanfield", "fullrank"):
            raise ValueError("VI algorithm must be meanfield or fullrank.")
        for key in ("iter", "grad_samples", "elbo_samples", "eval_elbo"):
            _minimum(fields, key, 1)
        _minimum(fields, "draws", 2)
        _minimum(fields, "adapt_iter", 0)
        for key in ("eta", "tol_rel_obj"):
            if fields[key] <= 0:
                raise ValueError(f"{key} must be greater than 0.")
    elif method == "mcmc":
        for key in ("chains", "parallel_chains", "iter_sampling", "max_treedepth"):
            _minimum(fields, key, 1)
        _minimum(fields, "iter_warmup", 0)
        if fields["chains"] * fields["iter_sampling"] < 2:
            raise ValueError("At least two MCMC draws are required.")
        if not 0 < fields["adapt_delta"] < 1:
            raise ValueError("adapt_delta must be between 0 and 1.")
        if fields["parallel_chains"] > fields["chains"]:
            raise ValueError("parallel_chains must not exceed chains.")


def _validate_data_options(fields):
    if "batch_observation_count" in fields:
        _minimum(fields, "batch_observation_count", MIN_OBSERVATION_COUNT)
    maximum = fields.get("maximum_observation_count")
    if maximum:
        try:
            maximum = int(maximum)
        except ValueError as error:
            raise ValueError("Maximum observations must be an integer.") from error
        if maximum < MIN_OBSERVATION_COUNT:
            raise ValueError(
                f"Maximum observations must be at least {MIN_OBSERVATION_COUNT}."
            )
    for key in ("prediction_count", "prediction_sample_count"):
        if key in fields:
            _minimum(fields, key, 0)
    if (
        "observation_interval_seconds" in fields
        and fields["observation_interval_seconds"] is not None
        and fields["observation_interval_seconds"] <= 0
    ):
        raise ValueError("Observation interval must be greater than 0.")
    for key in ("position_noise_std_m", "position_noise_seed", "inference_seed"):
        if key in fields:
            _minimum(fields, key, 0)
    if (
        "playback_interval_seconds" in fields
        and fields["playback_interval_seconds"] <= 0
    ):
        raise ValueError("Playback interval must be greater than 0.")
    if "follow_ship_view_span_m" in fields and fields["follow_ship_view_span_m"] <= 0:
        raise ValueError("Follow-ship view span must be greater than 0.")
    if "metric_window_width" in fields and fields["metric_window_width"] <= 0:
        raise ValueError("Metric window width must be greater than 0.")
    if "coordinate_display_mode" in fields:
        fields["coordinate_display_mode"] = normalize_coordinate_display_mode(
            fields["coordinate_display_mode"]
        )
    if "prediction_region_style" in fields:
        fields["prediction_region_style"] = normalize_prediction_region_style(
            fields["prediction_region_style"]
        )


def validate_dialog_values(group, values):
    """Validate one dialog independently, without needing a valid CSV selection."""
    defaults = _defaults()
    if group not in {"plot", "playback"} and group not in defaults:
        raise ValueError(f"Unbekannter Einstellungsbereich: {group}")
    if group == "plot":
        fields = {key: defaults["data"][key] for key in PLOT_DISPLAY_FIELDS}
    elif group == "playback":
        fields = {
            "playback_interval_seconds": defaults["data"]["playback_interval_seconds"]
        }
    else:
        fields = defaults[group]
    if group == "data":
        fields = {key: fields[key] for key in DATA_OPTION_FIELDS if key in values}
    parsed = _parse_group(values, fields)
    if group in {"data", "plot", "playback"}:
        _validate_data_options(parsed)
    elif group == "priors":
        BayesianCTRVPriors(**parsed)
    elif group == "smc":
        type(create_default_ctrv_smc_config())(**parsed)
    else:
        _validate_batch(group, parsed)
    return parsed


def parse_settings(values) -> ExplorerSettings:
    """Validate edits before replacing a working analysis; ignore inactive methods."""
    defaults = _defaults()
    data = _parse_group(values["data"], defaults["data"])
    data["inference_method"] = normalize_inference_method(data["inference_method"])
    data_file = Path(data.pop("data_file"))
    if not data_file.is_file():
        raise ValueError("Select an existing CSV file.")
    method = data["inference_method"]
    if method not in METHODS:
        raise ValueError("Inference method must be smc, vi, or mcmc.")
    maximum = data["maximum_observation_count"]
    try:
        data["maximum_observation_count"] = int(maximum) if maximum else None
    except ValueError as error:
        raise ValueError("Maximum observations must be an integer.") from error
    if maximum:
        _minimum(data, "maximum_observation_count", MIN_OBSERVATION_COUNT)
    for key in ("start_index",):
        _minimum(data, key, 0)
    _validate_data_options(data)
    playback_interval_seconds = data.pop("playback_interval_seconds")
    interval = max(1, round(playback_interval_seconds * 1_000))
    coordinate_display_mode = data.pop("coordinate_display_mode")
    prediction_region_style = data.pop("prediction_region_style")
    follow_ship_view_span_m = data.pop("follow_ship_view_span_m")
    metric_window_width = data.pop("metric_window_width")
    display_options = {key: data.pop(key) for key in DISPLAY_OPTION_FIELDS}
    priors = BayesianCTRVPriors(**_parse_group(values["priors"], defaults["priors"]))
    defaults[method] = _parse_group(values[method], defaults[method])
    _validate_batch(method, defaults[method])
    smc = type(create_default_ctrv_smc_config())(**defaults["smc"])
    return ExplorerSettings(
        AnalysisSettings(
            data_file=data_file,
            experiment=PosteriorDashboardConfig(**data),
            priors=priors,
            vi_config=defaults["vi"],
            mcmc_config=defaults["mcmc"],
            smc_config=smc,
        ),
        playback_interval_ms=interval,
        coordinate_display_mode=coordinate_display_mode,
        prediction_region_style=prediction_region_style,
        follow_ship_view_span_m=follow_ship_view_span_m,
        metric_window_width=metric_window_width,
        **display_options,
    )
