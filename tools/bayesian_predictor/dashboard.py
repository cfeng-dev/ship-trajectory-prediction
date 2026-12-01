"""Interactive trajectory and posterior dashboard for Bayesian CTRV updates."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from time import perf_counter
from types import MappingProxyType

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.layout_engine import LayoutEngine
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider

import bayestraj.inference.configuration as inference
import bayestraj.inference.ctrv_cmdstan as batch_inference
import bayestraj.inference.ctrv_smc as smc
import bayestraj.models.bayesian_ctrv as bayesian_model
import bayestraj.numeric_validation as numeric_validation
import bayestraj.observations.io as observations_io
import bayestraj.observations.window as observation_window
import bayestraj.validation.bayesian_ctrv_prior_posterior as prior_posterior
import bayestraj.validation.metrics as validation_metrics
import bayestraj.validation.prediction_plotting as prediction_plotting
import bayestraj.validation.reporting as reporting
import bayestraj.validation.runtime_plotting as metric_plotting
from bayestraj.inference.br24_radar_tracker import BR24BayesianRadarTracker
from bayestraj.observations.br24 import (
    br24_measurement_covariance,
    is_br24_associated_input,
    is_br24_tracking_input,
    read_br24_associated_input,
    read_br24_tracking_input,
    read_br24_tracking_reference,
)
from bayestraj.observations.coordinates import (
    calculate_motion_from_positions,
    calculate_signed_turn_rate_from_yaw,
)

from . import coordinates
from .localization import localize_figure, normalize_language, translate

PARAMETER_NAMES = prior_posterior.PARAMETER_NAMES
REFERENCE_POSITION_COLUMNS = observations_io.REFERENCE_POSITION_COLUMNS
REFERENCE_MOTION_COLUMNS = observations_io.REFERENCE_MOTION_COLUMNS
PARAMETER_GROUPS = {
    "motion": (
        "current_speed",
        "current_heading",
        "current_turn_rate",
    ),
    "noise": (
        "position_observation_noise",
        "speed_process_noise",
        "turn_rate_process_noise",
    ),
}
NOISE_PARAMETER_NAMES = frozenset(PARAMETER_GROUPS["noise"])
PARAMETER_POSTERIOR_MINIMUM_OBSERVATION_COUNTS = {
    "current_speed": 2,
    "current_heading": 2,
    "current_turn_rate": 2,
    "position_observation_noise": 2,
    "speed_process_noise": 2,
    "turn_rate_process_noise": 2,
}
PARAMETER_PRIOR_TITLES = {
    "current_speed": "Initial speed prior",
    "current_heading": "Initial heading prior",
    "current_turn_rate": "Initial turn-rate prior",
    "position_observation_noise": "Initial position-observation-noise prior",
    "speed_process_noise": "Initial speed-process-noise prior",
    "turn_rate_process_noise": "Initial turn-rate-process-noise prior",
}
PARAMETER_POSTERIOR_TITLES = {
    "current_speed": "Speed posterior",
    "current_heading": "Heading posterior",
    "current_turn_rate": "Turn-rate posterior",
    "position_observation_noise": "Position-observation-noise posterior",
    "speed_process_noise": "Speed-process-noise posterior",
    "turn_rate_process_noise": "Turn-rate-process-noise posterior",
}
PARAMETER_GROUP_LABELS = {
    "motion": "Motion state",
    "noise": "Uncertainties",
    "metrics": "Metrics",
}
METRIC_DISPLAY_GROUPS = metric_plotting.METRIC_DISPLAY_GROUPS
METRIC_DISPLAY_FIELDS = metric_plotting.METRIC_DISPLAY_FIELDS
METRIC_CURVES = metric_plotting.METRIC_CURVES
FIGURE_SIZE = (15.0, 8.5)
DEFAULT_PLAYBACK_INTERVAL_MS = 1_000
DEFAULT_PREDICTION_COUNT = 3
DEFAULT_PREDICTION_SAMPLE_COUNT = 20
DEFAULT_METRIC_WINDOW_WIDTH = metric_plotting.DEFAULT_METRIC_WINDOW_WIDTH
DEFAULT_BATCH_OBSERVATION_COUNT = inference.DEFAULT_CTRV_ROLLING_OBSERVATION_COUNT
ANALYSIS_METRICS_MINIMUM_OBSERVATION_COUNT = 2
FOLLOW_SHIP_VIEW_SPAN_METERS = 100.0
COORDINATE_DISPLAY_MODES = ("m", "km")
PREDICTION_REGION_STYLES = (
    "funnel",
    "density_regions",
    "ellipses",
    "horizon_density_contours",
    "density_contours",
    "none",
)
PREDICTION_REGION_STYLE_DISPLAY_LABELS = {
    "funnel": "Horizon density region",
    "density_regions": "Per-step density regions",
    "ellipses": "Covariance ellipses",
    "horizon_density_contours": "Horizon density contours",
    "density_contours": "Per-step density contours",
    "none": "No uncertainty region",
}
PREDICTION_REGION_STYLE_DISPLAY_OPTIONS = tuple(
    PREDICTION_REGION_STYLE_DISPLAY_LABELS[style] for style in PREDICTION_REGION_STYLES
)


def _format_decimal_log_tick(value, _position):
    """Format a positive logarithmic tick without exponent notation."""
    return np.format_float_positional(value, trim="-")


def normalize_coordinate_display_mode(coordinate_display_mode):
    """Return the supported display mode, falling back to metres with a warning."""
    if isinstance(coordinate_display_mode, str):
        normalized_mode = coordinate_display_mode.strip().lower()
        if normalized_mode in COORDINATE_DISPLAY_MODES:
            return normalized_mode
    warnings.warn(
        f"Invalid plot coordinate mode {coordinate_display_mode!r}; falling back "
        "to 'm'. Use 'm' or 'km'.",
        UserWarning,
        stacklevel=2,
    )
    return "m"


def normalize_prediction_region_style(prediction_region_style):
    """Return one supported posterior-predictive region visualization."""
    if isinstance(prediction_region_style, str):
        normalized_style = translate(prediction_region_style.strip(), "en").lower()
        display_styles = {
            label.lower(): style
            for style, label in PREDICTION_REGION_STYLE_DISPLAY_LABELS.items()
        }
        normalized_style = display_styles.get(normalized_style, normalized_style)
        if normalized_style in PREDICTION_REGION_STYLES:
            return normalized_style
    supported = ", ".join(PREDICTION_REGION_STYLES)
    raise ValueError(f"prediction_region_style must be one of: {supported}.")


def _validate_follow_ship_view_span_m(value):
    """Return a finite positive follow-ship viewport span in metres."""
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "follow_ship_view_span_m must be a finite positive number."
        ) from error
    if not np.isfinite(value) or value <= 0:
        raise ValueError("follow_ship_view_span_m must be a finite positive number.")
    return value


@dataclass(frozen=True, slots=True)
class PosteriorDashboardConfig:
    """Configuration of one Bayesian CTRV posterior-update dashboard."""

    start_index: int
    maximum_observation_count: int | None
    position_noise_std_m: float
    position_noise_seed: int
    inference_method: str
    inference_seed: int
    prediction_count: int = DEFAULT_PREDICTION_COUNT
    prediction_sample_count: int = DEFAULT_PREDICTION_SAMPLE_COUNT
    observation_interval_seconds: float | None = None
    batch_observation_count: int = DEFAULT_BATCH_OBSERVATION_COUNT

    def __post_init__(self) -> None:
        """Normalize the selected batch or online inference method."""
        _, inference_method = inference.normalize_inference_method(
            self.inference_method,
            online_inference_methods=inference.CTRV_ONLINE_INFERENCE_METHODS,
        )
        object.__setattr__(self, "inference_method", inference_method)
        batch_observation_count = numeric_validation.validate_non_negative_integer(
            "batch_observation_count", self.batch_observation_count
        )
        if batch_observation_count < bayesian_model.MIN_OBSERVATION_COUNT:
            raise ValueError(
                "batch_observation_count must be at least "
                f"{bayesian_model.MIN_OBSERVATION_COUNT}."
            )
        object.__setattr__(self, "batch_observation_count", batch_observation_count)
        for name in ("prediction_count", "prediction_sample_count"):
            object.__setattr__(
                self,
                name,
                numeric_validation.validate_non_negative_integer(
                    name, getattr(self, name)
                ),
            )
        if self.observation_interval_seconds is not None:
            object.__setattr__(
                self,
                "observation_interval_seconds",
                numeric_validation.validate_positive_finite(
                    "observation_interval_seconds",
                    self.observation_interval_seconds,
                ),
            )


@dataclass(frozen=True, slots=True)
class PosteriorDashboardTrajectory:
    """Reference route, inference positions and their optional GPS origin."""

    reference_x: np.ndarray
    reference_y: np.ndarray
    observed_x: np.ndarray
    observed_y: np.ndarray
    reference_speed_mps: np.ndarray | None = None
    reference_heading_degrees: np.ndarray | None = None
    reference_turn_rate_degrees_per_second: np.ndarray | None = None
    reference_time_seconds: np.ndarray | None = None
    reference_longitude: float | None = None
    reference_latitude: float | None = None
    has_reference: bool = True
    reference_turn_rate_is_derived: bool = False
    reference_turn_rate_minimum_observation_count: int = 3
    reference_speed_is_derived: bool = False
    reference_heading_is_derived: bool = False
    reference_speed_minimum_observation_count: int = 2
    reference_heading_minimum_observation_count: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.has_reference, bool):
            raise TypeError("has_reference must be a boolean.")
        arrays = {
            name: np.asarray(getattr(self, name), dtype=float).copy()
            for name in (
                "reference_x",
                "reference_y",
                "observed_x",
                "observed_y",
            )
        }
        shapes = {values.shape for values in arrays.values()}
        if len(shapes) != 1 or any(values.ndim != 1 for values in arrays.values()):
            raise ValueError("Trajectory coordinates must be matching vectors.")
        if not arrays["reference_x"].size or any(
            not np.all(np.isfinite(values)) for values in arrays.values()
        ):
            raise ValueError("Trajectory coordinates must be finite and non-empty.")
        for name, values in arrays.items():
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        for name in (
            "reference_speed_mps",
            "reference_heading_degrees",
            "reference_turn_rate_degrees_per_second",
            "reference_time_seconds",
        ):
            values = getattr(self, name)
            if values is None:
                values = np.full(arrays["reference_x"].shape, np.nan)
            else:
                values = np.asarray(values, dtype=float).copy()
                if values.shape != arrays["reference_x"].shape or values.ndim != 1:
                    raise ValueError(f"{name} must match the trajectory coordinates.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        longitude = self.reference_longitude
        latitude = self.reference_latitude
        if (longitude is None) != (latitude is None):
            raise ValueError(
                "reference_longitude and reference_latitude must be provided together."
            )
        if longitude is not None:
            try:
                longitude = float(longitude)
                latitude = float(latitude)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "reference_longitude and reference_latitude must be numeric."
                ) from error
            if not np.isfinite(longitude) or not np.isfinite(latitude):
                raise ValueError(
                    "reference_longitude and reference_latitude must be finite."
                )
            if not -90.0 < latitude < 90.0:
                raise ValueError(
                    "reference_latitude must be between -90 and 90 degrees."
                )
            object.__setattr__(self, "reference_longitude", longitude)
            object.__setattr__(self, "reference_latitude", latitude)

    def reference_state_at(self, observation_count, *, coordinate_display_mode="m"):
        """Return identifiable reference values and time since the input start."""
        observation_count = int(observation_count)
        coordinate_display_mode = normalize_coordinate_display_mode(
            coordinate_display_mode
        )
        if observation_count <= 0 or not self.has_reference:
            return (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                coordinate_display_mode,
                np.nan,
            )
        index = min(max(observation_count - 1, 0), len(self.reference_x) - 1)
        x, y = self.reference_x[index], self.reference_y[index]
        if coordinate_display_mode == "km":
            x /= coordinates.METERS_PER_KILOMETER
            y /= coordinates.METERS_PER_KILOMETER
        elif coordinate_display_mode == "gps":
            if self.reference_longitude is None or self.reference_latitude is None:
                raise ValueError("GPS display requires a reference GPS position.")
            longitude, latitude = coordinates.local_to_gps_coordinates(
                np.asarray([x]),
                np.asarray([y]),
                self.reference_longitude,
                self.reference_latitude,
            )
            x, y = longitude[0], latitude[0]
        return (
            x,
            y,
            self.reference_heading_degrees[index]
            if observation_count >= self.reference_heading_minimum_observation_count
            else np.nan,
            self.reference_speed_mps[index]
            if observation_count >= self.reference_speed_minimum_observation_count
            else np.nan,
            (
                self.reference_turn_rate_degrees_per_second[index]
                if observation_count
                >= self.reference_turn_rate_minimum_observation_count
                else np.nan
            ),
            coordinate_display_mode,
            self.reference_time_seconds[index] - self.reference_time_seconds[0],
        )


@dataclass(frozen=True, slots=True)
class PosteriorDashboardForecast:
    """Immutable latent forecast for one cached posterior stage.

    Positions are local metres; offsets are seconds after the last observation.
    Full paired draws define regions and metrics, while a limited subset is retained
    separately for displaying sample paths. Optional origins belong to that subset
    at the current observation time, not to the future-only metric arrays.
    Observation-noise draws remain available separately; latent NLPD uses positions.
    """

    time_offsets_seconds: np.ndarray
    median_positions: np.ndarray
    sample_positions: np.ndarray
    posterior_positions: np.ndarray | None = None
    sample_origin_positions: np.ndarray | None = None
    position_observation_noise_samples: np.ndarray | None = None
    mean_positions: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        offsets = np.asarray(self.time_offsets_seconds, dtype=float).copy()
        median = np.asarray(self.median_positions, dtype=float).copy()
        samples = np.asarray(self.sample_positions, dtype=float).copy()
        posterior = (
            samples.copy()
            if self.posterior_positions is None
            else np.asarray(self.posterior_positions, dtype=float).copy()
        )
        origins = (
            None
            if self.sample_origin_positions is None
            else np.asarray(self.sample_origin_positions, dtype=float).copy()
        )
        numeric_validation.validate_finite_vector("time_offsets_seconds", offsets)
        if offsets[0] <= 0 or np.any(np.diff(offsets) <= 0):
            raise ValueError(
                "Forecast offsets must be positive and strictly increasing."
            )
        if (
            median.shape != (offsets.size, 2)
            or samples.ndim != 3
            or samples.shape[1:] != median.shape
            or posterior.ndim != 3
            or posterior.shape[1:] != median.shape
            or not np.all(np.isfinite(median))
            or not np.all(np.isfinite(samples))
            or not np.all(np.isfinite(posterior))
        ):
            raise ValueError(
                "Forecast positions must be finite, matching (time, xy) arrays."
            )
        if self.position_observation_noise_samples is not None:
            noise = np.asarray(
                self.position_observation_noise_samples, dtype=float
            ).copy()
            if (
                noise.shape != (posterior.shape[0],)
                or noise.size == 0
                or not np.all(np.isfinite(noise))
                or np.any(noise <= 0.0)
            ):
                raise ValueError(
                    "Forecast observation-noise draws must be positive, finite, "
                    "and paired with all posterior positions."
                )
            noise.setflags(write=False)
            object.__setattr__(self, "position_observation_noise_samples", noise)
        if origins is not None:
            if origins.shape != (samples.shape[0], 2) or not np.all(
                np.isfinite(origins)
            ):
                raise ValueError(
                    "Sample origins must be finite matching (sample, xy) positions."
                )
            origins.setflags(write=False)
            object.__setattr__(self, "sample_origin_positions", origins)
        for name, values in (
            ("time_offsets_seconds", offsets),
            ("median_positions", median),
            ("sample_positions", samples),
            ("posterior_positions", posterior),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if len(posterior):
            mean = np.mean(posterior, axis=0)
            mean.setflags(write=False)
            object.__setattr__(self, "mean_positions", mean)


@dataclass(frozen=True, slots=True)
class DashboardAnalysisMetrics:
    """Forecast accuracy and computation diagnostics for one displayed stage."""

    ade_m: float | None
    fde_m: float | None
    rmse_m: float | None
    energy_score_m: float | None
    negative_log_predictive_density: float | None
    joint_coverage_50_count: int
    joint_coverage_90_count: int
    joint_coverage_total: int
    fit_runtime_seconds: float | None
    student_t_negative_log_predictive_density: float | None = None


@dataclass(frozen=True, slots=True)
class PosteriorDashboardUpdate:
    """All parameter draws and diagnostics after one inference stage."""

    observation_count: int
    samples_by_parameter: dict[str, np.ndarray]
    effective_sample_size: float | None = None
    particle_count: int | None = None
    resample_count: int | None = None
    predictive_log_density: float | None = None
    forecast: PosteriorDashboardForecast | None = None
    fit_runtime_seconds: float | None = None
    is_prior_predictive: bool = False
    tracked_positions: np.ndarray | None = None
    radar_tracking_active: bool = False
    radar_detection_id: int | None = None
    radar_nis: float | None = None
    radar_measurement_covariance: np.ndarray | None = None
    radar_cycle_counter: int | None = None
    associated_input: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.is_prior_predictive, bool):
            raise TypeError("is_prior_predictive must be a boolean.")
        if not isinstance(self.associated_input, bool):
            raise TypeError("associated_input must be a boolean.")
        if self.tracked_positions is not None:
            tracked_positions = np.asarray(self.tracked_positions, dtype=float).copy()
            if tracked_positions.shape != (self.observation_count, 2) or not np.all(
                np.isfinite(tracked_positions)
            ):
                raise ValueError(
                    "tracked_positions must be finite with shape (observation_count, 2)."
                )
            tracked_positions.setflags(write=False)
            object.__setattr__(self, "tracked_positions", tracked_positions)
        if self.radar_detection_id is not None and (
            isinstance(self.radar_detection_id, bool)
            or not isinstance(self.radar_detection_id, (int, np.integer))
            or self.radar_detection_id < 1
        ):
            raise ValueError("radar_detection_id must be a positive integer or None.")
        if self.radar_nis is not None and (
            not np.isfinite(self.radar_nis) or self.radar_nis < 0
        ):
            raise ValueError("radar_nis must be finite and non-negative or None.")
        if self.radar_cycle_counter is not None and (
            isinstance(self.radar_cycle_counter, bool)
            or not isinstance(self.radar_cycle_counter, (int, np.integer))
            or self.radar_cycle_counter < 0
        ):
            raise ValueError(
                "radar_cycle_counter must be a non-negative integer or None."
            )
        if not isinstance(self.radar_tracking_active, bool):
            raise TypeError("radar_tracking_active must be a boolean.")
        if self.radar_measurement_covariance is not None:
            covariance = np.asarray(
                self.radar_measurement_covariance, dtype=float
            ).copy()
            if (
                covariance.shape != (2, 2)
                or not np.all(np.isfinite(covariance))
                or not np.allclose(covariance, covariance.T)
            ):
                raise ValueError(
                    "radar_measurement_covariance must be a finite symmetric (2, 2) matrix."
                )
            covariance.setflags(write=False)
            object.__setattr__(self, "radar_measurement_covariance", covariance)
        if self.forecast is not None and not isinstance(
            self.forecast, PosteriorDashboardForecast
        ):
            raise TypeError("forecast must be a PosteriorDashboardForecast or None.")
        if self.fit_runtime_seconds is not None and (
            not np.isfinite(self.fit_runtime_seconds) or self.fit_runtime_seconds < 0
        ):
            raise ValueError("fit_runtime_seconds must be finite and non-negative.")
        if self.predictive_log_density is not None and not np.isfinite(
            self.predictive_log_density
        ):
            raise ValueError("predictive_log_density must be finite or None.")
        if (
            isinstance(self.observation_count, bool)
            or not isinstance(self.observation_count, int)
            or self.observation_count < 1
        ):
            raise ValueError("observation_count must be a positive integer.")
        if tuple(self.samples_by_parameter) != PARAMETER_NAMES:
            raise ValueError(
                "samples_by_parameter must contain all dashboard parameters in order."
            )
        samples_by_parameter = {}
        for name, samples in self.samples_by_parameter.items():
            samples = np.asarray(samples, dtype=float).copy()
            if (
                samples.ndim != 1
                or samples.size < 2
                or not np.all(np.isfinite(samples))
            ):
                raise ValueError(
                    "Each dashboard parameter must contain at least two finite draws."
                )
            samples.setflags(write=False)
            samples_by_parameter[name] = samples
        object.__setattr__(
            self,
            "samples_by_parameter",
            MappingProxyType(samples_by_parameter),
        )


@dataclass(frozen=True, slots=True)
class RadarAssociationDiagnostics:
    """Displayed BR24 association decision and its Cartesian measurement noise."""

    status: str
    detection_id: int | None
    nis: float | None
    measurement_covariance: np.ndarray | None
    cycle_counter: int | None = None


def radar_association_diagnostics_at(updates_by_count, observation_count):
    """Return initialization, supplied-fix or raw-association display details."""
    update = updates_by_count.get(observation_count)
    if update is None or not update.radar_tracking_active:
        return None
    if update.radar_detection_id is None:
        return RadarAssociationDiagnostics(
            status="prediction_only",
            detection_id=None,
            nis=None,
            measurement_covariance=None,
            cycle_counter=update.radar_cycle_counter,
        )
    return RadarAssociationDiagnostics(
        status=(
            "initialization"
            if update.observation_count == 1
            else "provided"
            if update.associated_input
            else "accepted"
        ),
        detection_id=update.radar_detection_id,
        nis=update.radar_nis,
        measurement_covariance=update.radar_measurement_covariance,
        cycle_counter=update.radar_cycle_counter,
    )


def _posterior_dashboard_title(observation_count, update) -> str:
    phase = (
        "prior prediction"
        if update is not None and update.is_prior_predictive
        else "posterior update"
    )
    return f"Bayesian CTRV {phase} — N = {observation_count}"


def posterior_medians_at(updates_by_count, observation_count):
    """Return the posterior medians available at one display stage."""
    update = updates_by_count.get(observation_count)
    if update is None:
        return None
    return {
        parameter_name: (
            float(np.median(update.samples_by_parameter[parameter_name]))
            if observation_count
            >= PARAMETER_POSTERIOR_MINIMUM_OBSERVATION_COUNTS[parameter_name]
            else None
        )
        for parameter_name in PARAMETER_NAMES
    }


def analysis_metrics_at(
    trajectory, updates_by_count, observation_count, *, forecast_metrics_by_count=None
):
    """Evaluate the displayed forecast and all available 50%/90% regions."""
    if forecast_metrics_by_count is not None:
        current = forecast_metrics_by_count.get(observation_count)
        if current is None:
            current = analysis_metrics_at(trajectory, {}, observation_count)
        records = [
            metrics
            for count, metrics in forecast_metrics_by_count.items()
            if ANALYSIS_METRICS_MINIMUM_OBSERVATION_COUNT <= count <= observation_count
        ]
        return replace(
            current,
            joint_coverage_50_count=sum(
                record.joint_coverage_50_count for record in records
            ),
            joint_coverage_90_count=sum(
                record.joint_coverage_90_count for record in records
            ),
            joint_coverage_total=sum(record.joint_coverage_total for record in records),
        )
    if observation_count < ANALYSIS_METRICS_MINIMUM_OBSERVATION_COUNT:
        return DashboardAnalysisMetrics(
            ade_m=None,
            fde_m=None,
            rmse_m=None,
            energy_score_m=None,
            negative_log_predictive_density=None,
            joint_coverage_50_count=0,
            joint_coverage_90_count=0,
            joint_coverage_total=0,
            fit_runtime_seconds=None,
        )
    update = updates_by_count.get(observation_count)
    if not trajectory.has_reference:
        return DashboardAnalysisMetrics(
            ade_m=None,
            fde_m=None,
            rmse_m=None,
            energy_score_m=None,
            negative_log_predictive_density=None,
            joint_coverage_50_count=0,
            joint_coverage_90_count=0,
            joint_coverage_total=0,
            fit_runtime_seconds=(
                None if update is None else update.fit_runtime_seconds
            ),
        )
    forecast = None if update is None else update.forecast
    ade_m, fde_m, rmse_m, energy_score_m = None, None, None, None
    negative_log_predictive_density = None
    student_t_negative_log_predictive_density = None
    if forecast is not None:
        actual_positions = _forecast_reference_positions(trajectory, update)
        if actual_positions.size and forecast.mean_positions is not None:
            errors_m = np.linalg.norm(
                forecast.mean_positions[: len(actual_positions)] - actual_positions,
                axis=1,
            )
            ade_m = float(np.mean(errors_m))
            fde_m = float(errors_m[-1])
            rmse_m = float(np.sqrt(np.mean(errors_m**2)))
            if forecast.posterior_positions.shape[0]:
                means, covariances = validation_metrics.latent_position_moments(
                    forecast.posterior_positions[:, : len(actual_positions), 0],
                    forecast.posterior_positions[:, : len(actual_positions), 1],
                )
                scores = validation_metrics.gaussian_position_metrics(
                    actual_positions, means, covariances
                )
                energy_score_m = float(np.mean(scores["energy_score_m"]))
                negative_log_predictive_density = float(
                    np.mean(scores["negative_log_predictive_density"])
                )
                student_t_negative_log_predictive_density = float(
                    np.mean(
                        validation_metrics.student_t_nlpd_from_gaussian(
                            scores["negative_log_predictive_density"],
                            scores["squared_mahalanobis_distance"],
                        )
                    )
                )

    covered_50_count, covered_90_count, total_count = 0, 0, 0
    for count, cached_update in updates_by_count.items():
        if (
            count < ANALYSIS_METRICS_MINIMUM_OBSERVATION_COUNT
            or count > observation_count
            or cached_update.forecast is None
        ):
            continue
        forecast = cached_update.forecast
        actual_positions = _forecast_reference_positions(trajectory, cached_update)
        sample_count = min(
            len(actual_positions),
            forecast.posterior_positions.shape[1],
        )
        if forecast.posterior_positions.shape[0] == 0 or sample_count == 0:
            continue
        means, covariances = validation_metrics.latent_position_moments(
            forecast.posterior_positions[:, :sample_count, 0],
            forecast.posterior_positions[:, :sample_count, 1],
        )
        coverage = validation_metrics.gaussian_position_coverage(
            actual_positions[:sample_count], means, covariances
        )
        covered_50_count += int(np.count_nonzero(coverage[0.5]))
        covered_90_count += int(np.count_nonzero(coverage[0.9]))
        total_count += sample_count
    return DashboardAnalysisMetrics(
        ade_m=ade_m,
        fde_m=fde_m,
        rmse_m=rmse_m,
        energy_score_m=energy_score_m,
        negative_log_predictive_density=negative_log_predictive_density,
        joint_coverage_50_count=covered_50_count,
        joint_coverage_90_count=covered_90_count,
        joint_coverage_total=total_count,
        fit_runtime_seconds=(None if update is None else update.fit_runtime_seconds),
        student_t_negative_log_predictive_density=student_t_negative_log_predictive_density,
    )


def _forecast_energy_score(sample_positions, actual_positions):
    """Return the shared Gaussian moment Energy Score of one forecast."""
    samples = np.asarray(sample_positions, dtype=float)
    means, covariances = validation_metrics.latent_position_moments(
        samples[:, :, 0].T, samples[:, :, 1].T
    )
    return float(
        np.mean(
            validation_metrics.gaussian_position_metrics(
                actual_positions, means, covariances
            )["energy_score_m"]
        )
    )


def _forecast_reference_positions(trajectory, update):
    """Return held-out reference positions aligned with one forecast update."""
    forecast = update.forecast
    if forecast is None:
        return np.empty((0, 2))
    start_index = update.observation_count
    stop_index = min(
        start_index + len(forecast.median_positions), len(trajectory.reference_x)
    )
    return np.column_stack(
        (
            trajectory.reference_x[start_index:stop_index],
            trajectory.reference_y[start_index:stop_index],
        )
    )


def _fit_trajectory_limits_to_axes(axis, *, keep_height=False):
    """Contain the viewport at the requested spatial aspect before drawing."""
    aspect = axis.get_aspect()
    if aspect == "auto":
        return
    figure = axis.get_figure()
    position = axis.get_position(original=True)
    box_width = position.width * figure.get_figwidth()
    box_height = position.height * figure.get_figheight()
    x_limits, y_limits = np.asarray(axis.get_xlim()), np.asarray(axis.get_ylim())
    x_span, y_span = abs(np.diff(x_limits)[0]), abs(np.diff(y_limits)[0])
    if min(box_width, box_height, x_span, y_span) <= 0:
        return
    ratio = box_height / box_width / float(aspect)
    if np.isclose(y_span / x_span, ratio, rtol=1e-9, atol=0):
        return
    if y_span < ratio * x_span and not (
        keep_height or getattr(axis, "_follow_ship", False)
    ):
        half_span = ratio * x_span / 2
        center = y_limits.mean()
        limits = (center - half_span, center + half_span)
        axis.set_ylim(limits if y_limits[0] < y_limits[1] else limits[::-1])
    else:
        half_span = y_span / ratio / 2
        center = x_limits.mean()
        limits = (center - half_span, center + half_span)
        axis.set_xlim(limits if x_limits[0] < x_limits[1] else limits[::-1])


def _locate_trajectory_axes(axis, _renderer):
    # Matplotlib checks aspect before layout as well as when drawing the axes.
    _fit_trajectory_limits_to_axes(axis)
    return axis.get_position(original=True)


class _PosteriorDashboardLayout(LayoutEngine):
    """Keep text-sized clearances during resize and toolbar view restoration."""

    _adjust_compatible = True
    _colorbar_gridspec = False

    def __init__(
        self,
        trajectory_axis,
        posterior_axes_by_group,
        playback_axis,
        slider_axis,
        selector_axis,
        follow_axis,
        settings_axis=None,
        metric_axes=(),
        metric_density_axis=None,
        *,
        single_metric_layout=False,
    ):
        super().__init__()
        self.trajectory_axis = trajectory_axis
        self.posterior_axes_by_group = posterior_axes_by_group
        self.playback_axis = playback_axis
        self.slider_axis = slider_axis
        self.selector_axis = selector_axis
        self.follow_axis = follow_axis
        self.settings_axis = settings_axis
        self.metric_axes = metric_axes
        self.metric_density_axis = metric_density_axis
        self.single_metric_layout = single_metric_layout
        self.show_metric_density_axis = False
        self.metric_value_limits = {}
        self.metric_display_limits = {}
        self.display_mode = "compact"
        self.active_group = "motion"

    def execute(self, figure, *, keep_trajectory_height=False) -> None:
        """Reserve fixed-point gaps and a separate footer before every draw.

        Fonts have fixed point sizes, so percentage-only gaps become too small
        in an embedded window. The lower bounds only guard transient, near-zero
        canvas sizes during packing.
        """
        width_points = max(400.0, figure.get_figwidth() * 72.0)
        height_points = max(320.0, figure.get_figheight() * 72.0)
        bottom_margin = 116.0  # Footer, its title, x labels and clear separation.
        top_margin = 52.0  # Figure title and top-panel title.
        panel_gap = 58.0  # Upper x label, lower title and breathing room.
        panel_height = max(
            1.0, (height_points - bottom_margin - top_margin - 2 * panel_gap) / 3
        )
        grid = (
            self.posterior_axes_by_group["motion"][0].get_subplotspec().get_gridspec()
        )
        show_metrics = self.active_group == "metrics"
        stacked = show_metrics and self.single_metric_layout
        grid.update(
            left=max(0.06, 76.0 / width_points),
            right=0.93 if show_metrics and not stacked else 0.98,
            bottom=bottom_margin / height_points,
            top=1.0 - top_margin / height_points,
            hspace=panel_gap / panel_height,
            wspace=0.28,
        )
        # GridSpec.update only moves pyplot-managed axes automatically. Embedded
        # Figures have no pyplot manager, so apply their subplot positions too.
        motion_axes = self.posterior_axes_by_group["motion"]
        noise_axes = self.posterior_axes_by_group["noise"]
        metric_panel_height = max(
            1.0, (height_points - bottom_margin - top_margin - panel_gap) / 2
        )
        metric_grid = self.metric_axes[0].get_subplotspec().get_gridspec()
        metric_grid.update(
            left=grid.left if stacked else grid[0, 1].get_position(figure).x0,
            right=grid.right,
            bottom=grid.bottom,
            top=grid.top,
            hspace=panel_gap / metric_panel_height,
        )
        self.trajectory_axis.set_position(
            metric_grid[1].get_position(figure)
            if stacked
            else self.trajectory_axis.get_subplotspec().get_position(figure)
        )
        _fit_trajectory_limits_to_axes(
            self.trajectory_axis, keep_height=keep_trajectory_height
        )
        for index, axis in enumerate(self.metric_axes):
            axis.set_visible(show_metrics and (not stacked or index == 0))
            axis.set_position(axis.get_subplotspec().get_position(figure))
        if self.metric_density_axis is not None:
            self.metric_density_axis.set_visible(
                show_metrics and not stacked and self.show_metric_density_axis
            )
            self.metric_density_axis.set_position(self.metric_axes[1].get_position())
        if show_metrics:
            for axes in self.posterior_axes_by_group.values():
                for axis in axes:
                    axis.set_visible(False)
        elif self.display_mode == "expanded":
            for axis in (*motion_axes, *noise_axes):
                axis.set_visible(True)
                axis.set_position(axis.get_subplotspec().get_position(figure))
        else:
            for group, axes in self.posterior_axes_by_group.items():
                visible = group == self.active_group
                for index, axis in enumerate(axes):
                    axis.set_visible(visible)
                    if visible:
                        motion_position = (
                            motion_axes[index].get_subplotspec().get_position(figure)
                        )
                        noise_position = (
                            noise_axes[index].get_subplotspec().get_position(figure)
                        )
                        axis.set_position(
                            (
                                motion_position.x0,
                                motion_position.y0,
                                noise_position.x1 - motion_position.x0,
                                motion_position.height,
                            )
                        )
        playback_width = max(0.085, 64.0 / width_points)
        selector_width = max(0.2, 165.0 / width_points)
        selector_left = 0.97 - selector_width
        self.selector_axis.set_position(
            (
                selector_left,
                12.0 / height_points,
                selector_width,
                54.0 / height_points,
            )
        )
        slider_left = 0.07 + playback_width
        self.playback_axis.set_position(
            (0.025, 18.0 / height_points, playback_width, 28.0 / height_points)
        )
        follow_width_points = 95.0 if self.settings_axis is not None else 165.0
        self.follow_axis.set_position(
            (
                0.025,
                54.0 / height_points,
                follow_width_points / width_points,
                24.0 / height_points,
            )
        )
        if self.settings_axis is not None:
            self.settings_axis.set_position(
                (
                    0.025 + 100.0 / width_points,
                    54.0 / height_points,
                    110.0 / width_points,
                    24.0 / height_points,
                )
            )
        self.slider_axis.set_position(
            (
                slider_left,
                29.0 / height_points,
                selector_left - slider_left - max(0.06, 54.0 / width_points),
                10.0 / height_points,
            )
        )
        if show_metrics:
            self._reserve_metric_legend_space(figure)

    def _reserve_metric_legend_space(self, figure) -> None:
        metric_plotting.reserve_metric_legend_space(
            figure,
            self.metric_axes,
            self.metric_density_axis,
            self.metric_value_limits,
            self.metric_display_limits,
        )


class PosteriorDashboardNavigator:
    """Synchronize one route with posterior panels and cached forecast metrics."""

    def __init__(
        self,
        figure,
        trajectory_axis,
        posterior_axes,
        trajectory,
        priors,
        update_loader,
        *,
        maximum_observation_count,
        minimum_posterior_observation_count,
        show_legend,
        playback_interval_ms,
        request_update=None,
        prediction_count=0,
        coordinate_display_mode="m",
        posterior_axes_by_group=None,
        show_reference_trajectory=True,
        show_reference_points=False,
        show_observed_trajectory=True,
        show_current_position=True,
        show_sample_trajectories=True,
        connect_sample_trajectories=False,
        show_median_forecast=False,
        show_mean_forecast=True,
        show_forecast_points=True,
        show_prediction_region_50=True,
        show_prediction_region_90=True,
        show_prediction_region_99=False,
        prediction_region_style="funnel",
        follow_ship_view_span_m=FOLLOW_SHIP_VIEW_SPAN_METERS,
        metric_display_options=None,
        follow_metric_time=False,
        metric_window_width=DEFAULT_METRIC_WINDOW_WIDTH,
        single_metric_layout=False,
        on_state_change=None,
        on_metrics_change=None,
        on_medians_change=None,
        on_radar_association_change=None,
        settings_visible=True,
        on_settings_visibility_change=None,
        on_playback_change=None,
    ):
        self.figure = figure
        self.language = "en"
        self.trajectory_axis = trajectory_axis
        trajectory_axis.set_axes_locator(_locate_trajectory_axes)
        if posterior_axes_by_group is None:
            posterior_axes_by_group = {"motion": tuple(posterior_axes)}
        self.posterior_axes_by_group = {
            group: tuple(axes) for group, axes in posterior_axes_by_group.items()
        }
        self.posterior_axes = self.posterior_axes_by_group["motion"]
        metric_grid = figure.add_gridspec(2, 1)
        self.metric_axes = tuple(
            figure.add_subplot(metric_grid[row]) for row in range(2)
        )
        self.metric_density_axis = self.metric_axes[1].twinx()
        self.metric_display_options = dict.fromkeys(METRIC_DISPLAY_FIELDS, True)
        self.metric_y_scale = "linear"
        self.single_metric_layout = single_metric_layout
        self._set_metric_display_options(metric_display_options)
        if not isinstance(follow_metric_time, (bool, np.bool_)):
            raise ValueError("follow_metric_time must be a boolean.")
        self.follow_metric_time = bool(follow_metric_time)
        self.metric_window_width = numeric_validation.validate_positive_finite(
            "metric_window_width", metric_window_width
        )
        self.trajectory = trajectory
        self.priors = priors
        self._update_loader = update_loader
        self._request_update = request_update
        self._requested_observation_count = 0
        self._density_grids_dirty = False
        self.maximum_observation_count = maximum_observation_count
        self.minimum_posterior_observation_count = minimum_posterior_observation_count
        self.show_legend = show_legend
        self.show_reference_trajectory = (
            show_reference_trajectory and trajectory.has_reference
        )
        self.show_reference_points = show_reference_points
        self.show_observed_trajectory = show_observed_trajectory
        self.show_current_position = show_current_position
        self.show_sample_trajectories = show_sample_trajectories
        self.connect_sample_trajectories = connect_sample_trajectories
        self.show_median_forecast = show_median_forecast
        self.show_mean_forecast = show_mean_forecast
        self.show_forecast_points = show_forecast_points
        self.show_prediction_region_50 = show_prediction_region_50
        self.show_prediction_region_90 = show_prediction_region_90
        self.show_prediction_region_99 = show_prediction_region_99
        self.prediction_region_style = normalize_prediction_region_style(
            prediction_region_style
        )
        self.follow_ship_view_span_m = _validate_follow_ship_view_span_m(
            follow_ship_view_span_m
        )
        self.prediction_count = prediction_count
        self.coordinate_display_mode = normalize_coordinate_display_mode(
            coordinate_display_mode
        )
        self._reset_trajectory_view_for_coordinate_change = False
        self._validate_coordinate_display_mode()
        self._on_state_change = on_state_change
        self._on_metrics_change = on_metrics_change
        self._on_medians_change = on_medians_change
        self._on_radar_association_change = on_radar_association_change
        self._on_settings_visibility_change = on_settings_visibility_change
        self._on_playback_change = on_playback_change
        self._updates_by_count = {}
        self._forecast_metrics_by_count = {}
        self._observation_count = 0
        self._parameter_group = "motion"
        self._posterior_display_mode = "compact"
        self._trajectory_has_been_drawn = False
        self._follow_ship_view_needs_focus = True
        self._is_playing = False
        self._suspended = False
        self._slider_interaction_active = False
        self._specs_by_name = {
            name: prior_posterior.build_parameter_spec(name, priors)
            for name in PARAMETER_NAMES
        }
        self._x_values_by_name = {
            name: prior_posterior._build_density_grid(spec, priors, ())
            for name, spec in self._specs_by_name.items()
        }

        playback_axis = figure.add_axes((0.025, 0.05, 0.085, 0.055))
        self.playback_button = Button(playback_axis, "Start")
        self._playback_timer = figure.canvas.new_timer(interval=playback_interval_ms)
        self._playback_timer.add_callback(self.advance_playback)

        slider_axis = figure.add_axes((0.15, 0.065, 0.55, 0.035))
        slider_steps = np.arange(maximum_observation_count + 1, dtype=float)
        self.slider = Slider(
            slider_axis,
            "N",
            0,
            maximum_observation_count,
            valinit=0,
            valstep=slider_steps,
            valfmt=f"%0.0f/{maximum_observation_count}",
        )
        selector_axis = figure.add_axes((0.77, 0.035, 0.2, 0.1))
        self.group_selector = RadioButtons(
            selector_axis,
            tuple(PARAMETER_GROUP_LABELS.values()),
            active=0,
        )
        follow_axis = figure.add_axes((0.025, 0.08, 0.2, 0.04))
        follow_axis.set_frame_on(False)
        self.follow_checkbox = CheckButtons(
            follow_axis,
            ("Follow ship",),
            (True,),
            useblit=False,
            label_props={"fontsize": [10]},
            frame_props={"s": [196], "linewidth": [1.2]},
            check_props={"s": [196], "linewidth": [1.5]},
        )
        settings_axis = None
        self.settings_checkbox = None
        if on_settings_visibility_change is not None:
            settings_axis = figure.add_axes((0.13, 0.08, 0.2, 0.04))
            settings_axis.set_frame_on(False)
            self.settings_checkbox = CheckButtons(
                settings_axis,
                ("Show settings",),
                (bool(settings_visible),),
                useblit=False,
                label_props={"fontsize": [10]},
                frame_props={"s": [196], "linewidth": [1.2]},
                check_props={"s": [196], "linewidth": [1.5]},
            )
        self._slider_press_connection = figure.canvas.mpl_connect(
            "button_press_event",
            self._handle_mouse_press,
        )
        self._slider_release_connection = figure.canvas.mpl_connect(
            "button_release_event",
            self._handle_mouse_release,
        )
        self._key_press_connection = figure.canvas.mpl_connect(
            "key_press_event",
            self.handle_key_press,
        )
        self.playback_button.on_clicked(self.toggle_playback)
        self.group_selector.on_clicked(self._select_parameter_group)
        self.follow_checkbox.on_clicked(self._follow_ship_changed)
        if self.settings_checkbox is not None:
            self.settings_checkbox.on_clicked(self._settings_visibility_changed)
        layout = _PosteriorDashboardLayout(
            trajectory_axis,
            self.posterior_axes_by_group,
            playback_axis,
            slider_axis,
            selector_axis,
            follow_axis,
            settings_axis,
            self.metric_axes,
            self.metric_density_axis,
            single_metric_layout=single_metric_layout,
        )
        self._layout = layout
        figure.set_layout_engine(layout)
        layout.execute(figure)
        self.set_settings_visible(settings_visible)
        self._draw()

    @property
    def observation_count(self) -> int:
        """Return zero for the prior stage or the selected trajectory prefix."""
        return self._observation_count

    @property
    def parameter_group(self) -> str:
        """Return the key of the currently displayed parameter group."""
        return self._parameter_group

    @property
    def posterior_display_mode(self) -> str:
        """Return whether one or both posterior groups are currently visible."""
        return self._posterior_display_mode

    def set_posterior_display_mode(self, mode) -> None:
        """Show one selected group or both posterior groups side by side."""
        if mode not in {"compact", "expanded"}:
            raise ValueError("mode must be 'compact' or 'expanded'.")
        if self._posterior_display_mode == mode:
            return
        self._posterior_display_mode = mode
        self._layout.display_mode = mode
        self._layout.active_group = self._parameter_group
        self._layout.execute(self.figure)
        self._draw()
        self.figure.canvas.draw_idle()

    def set_settings_visible(self, visible) -> None:
        """Synchronize the settings checkbox and posterior-panel layout."""
        if not isinstance(visible, (bool, np.bool_)):
            raise ValueError("visible must be a boolean value.")
        visible = bool(visible)
        if (
            self.settings_checkbox is not None
            and self.settings_checkbox.get_status()[0] != visible
        ):
            eventson = self.settings_checkbox.eventson
            self.settings_checkbox.eventson = False
            try:
                self.settings_checkbox.set_active(0)
            finally:
                self.settings_checkbox.eventson = eventson
        self.set_posterior_display_mode("compact" if visible else "expanded")

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the three parameters visible in the posterior column."""
        return PARAMETER_GROUPS.get(self.parameter_group, ())

    @property
    def is_playing(self) -> bool:
        """Return whether automatic posterior playback is active."""
        return self._is_playing

    @property
    def is_waiting(self) -> bool:
        """Return whether the requested stage is still being computed."""
        return self._requested_observation_count != self.observation_count

    @property
    def requested_observation_count(self) -> int:
        """Return the navigation target, including a pending background update."""
        return self._requested_observation_count

    def accept_update(self, update) -> None:
        """Cache a background result on the UI thread and show it when requested."""
        if not isinstance(update, PosteriorDashboardUpdate):
            raise TypeError("update must be a PosteriorDashboardUpdate.")
        _validate_update_observation_count(
            update.observation_count,
            minimum=self.minimum_posterior_observation_count,
            maximum=self.maximum_observation_count,
        )
        self._cache_update(update)
        self._density_grids_dirty = True
        if self.is_waiting and not self._suspended:
            self._show_observation_count(self._requested_observation_count)

    def _cache_update(self, update) -> None:
        """Score a forecast once; later redraws only pool its coverage counts."""
        count = update.observation_count
        metrics = analysis_metrics_at(self.trajectory, {count: update}, count)
        self._updates_by_count[count] = update
        self._forecast_metrics_by_count[count] = metrics

    def set_suspended(self, suspended: bool) -> None:
        """Defer automatic drawing without changing the user's playback target."""
        if suspended == self._suspended:
            return
        self._suspended = suspended
        if suspended:
            self._playback_timer.stop()
        else:
            if self.is_waiting:
                self._show_observation_count(self._requested_observation_count)
            if self.is_playing:
                self._playback_timer.start()

    def pause_playback(self) -> None:
        """Pause immediately, retaining any in-flight result only in the cache."""
        self._stop_playback()
        if self._request_update is not None:
            self._requested_observation_count = self.observation_count
            self._request_update(self.observation_count)
            self.slider.set_val(self.observation_count)

    def set_playback_interval(self, interval_ms) -> None:
        """Apply a new timer interval while retaining the current playback state."""
        if (
            isinstance(interval_ms, bool)
            or not isinstance(interval_ms, int)
            or interval_ms < 1
        ):
            raise ValueError("playback_interval_ms must be a positive integer.")
        self._playback_timer.interval = interval_ms
        if self.is_playing and not self._suspended:
            self._playback_timer.stop()
            self._playback_timer.start()

    def disconnect(self) -> None:
        """Stop playback and release widget callbacks when an embedded view closes."""
        self._playback_timer.stop()
        self._set_playback_state(False)
        for connection in (
            self._slider_press_connection,
            self._slider_release_connection,
            self._key_press_connection,
        ):
            self.figure.canvas.mpl_disconnect(connection)
        widgets = [
            self.playback_button,
            self.slider,
            self.group_selector,
            self.follow_checkbox,
        ]
        if self.settings_checkbox is not None:
            widgets.append(self.settings_checkbox)
        for widget in widgets:
            widget.disconnect_events()

    def toggle_playback(self, _event) -> None:
        """Start, pause, or restart automatic posterior playback."""
        if self.is_playing:
            self.pause_playback()
            return
        if self.observation_count == self.maximum_observation_count:
            self.slider.set_val(0)
            self.show_selected_observation_count(None)
        self._set_playback_state(True)
        self._update_playback_button_label()
        if not self._suspended:
            self._playback_timer.start()

    def advance_playback(self) -> None:
        """Advance automatic playback by exactly one observation stage."""
        if not self.is_playing or self.is_waiting or self._suspended:
            return
        observation_count = self.observation_count + 1
        self.slider.set_val(observation_count)
        self._show_observation_count(observation_count)

    def show_selected_observation_count(self, _event) -> None:
        """Load missing stages and display the slider-selected observation count."""
        if self.is_playing:
            self._stop_playback()
        observation_count = int(round(self.slider.val))
        self._show_observation_count(observation_count)

    def _handle_mouse_press(self, event) -> None:
        self._slider_interaction_active = event.inaxes is self.slider.ax
        if self._slider_interaction_active and self.is_playing:
            self._playback_timer.stop()
        if (
            self.single_metric_layout
            and self.parameter_group == "metrics"
            and event.inaxes is self.metric_axes[0]
            and event.button == 1
            and event.xdata is not None
            and not getattr(self.figure.canvas.toolbar, "mode", "")
        ):
            origins, histories, _, _ = self._metric_history()
            eligible = np.flatnonzero(np.isfinite(histories[self._selected_metric()]))
            if eligible.size:
                index = eligible[np.argmin(np.abs(origins[eligible] - event.xdata))]
                self.slider.set_val(int(index) + 1)
                self.show_selected_observation_count(event)

    def _handle_mouse_release(self, event) -> None:
        if not self._slider_interaction_active:
            return
        self._slider_interaction_active = False
        self._show_observation_count(int(round(self.slider.val)))
        if self.is_playing and not self._suspended:
            self._playback_timer.start()

    def _show_observation_count(self, observation_count) -> None:
        self._requested_observation_count = observation_count
        if self._request_update is not None:
            self._request_update(observation_count)
        if observation_count == self.observation_count:
            return
        if observation_count == 0:
            self._observation_count = 0
            self._draw()
            self._update_playback_button_label()
            return

        loaded_update = self._density_grids_dirty
        for missing_count in range(
            self.minimum_posterior_observation_count,
            observation_count + 1,
        ):
            if missing_count in self._updates_by_count:
                continue
            if self._request_update is not None:
                return
            update = self._update_loader(missing_count)
            if not isinstance(update, PosteriorDashboardUpdate):
                raise TypeError("update_loader must return a PosteriorDashboardUpdate.")
            if update.observation_count != missing_count:
                raise ValueError(
                    "update_loader returned an unexpected observation count."
                )
            self._cache_update(update)
            loaded_update = True

        if loaded_update:
            self._update_density_grids()
            self._density_grids_dirty = False
        self._observation_count = observation_count
        self._draw()
        self._update_playback_button_label()
        if self.is_playing and self.observation_count == self.maximum_observation_count:
            self._stop_playback()

    def handle_key_press(self, event) -> None:
        """Control playback or move one stage with the supported keys."""
        if event.key in {" ", "space"}:
            self.toggle_playback(event)
            return
        if event.key not in {"left", "right"}:
            return
        if self.is_playing:
            self._stop_playback()
        step = -1 if event.key == "left" else 1
        observation_count = min(
            max(self.observation_count + step, 0),
            self.maximum_observation_count,
        )
        if observation_count == self.observation_count and not self.is_waiting:
            return
        self.slider.set_val(observation_count)
        self._show_observation_count(observation_count)

    def _select_parameter_group(self, selected_label) -> None:
        selected_label = translate(selected_label, "en")
        for group, label in PARAMETER_GROUP_LABELS.items():
            if selected_label == label:
                layout_changed = self.single_metric_layout and (
                    (group == "metrics") != (self._parameter_group == "metrics")
                )
                self._parameter_group = group
                self.posterior_axes = (
                    self.metric_axes
                    if group == "metrics"
                    else self.posterior_axes_by_group[group]
                )
                self._layout.active_group = group
                if layout_changed:
                    self._layout.execute(
                        self.figure,
                        keep_trajectory_height=self.follow_checkbox.get_status()[0],
                    )
                    self._follow_ship_view_needs_focus = (
                        self.follow_checkbox.get_status()[0]
                    )
                self._draw()
                return
        raise ValueError("The selected posterior group is unavailable.")

    def _set_playback_state(self, playing) -> None:
        if playing == self._is_playing:
            return
        self._is_playing = playing
        if self._on_playback_change is not None:
            self._on_playback_change(playing)

    def _stop_playback(self) -> None:
        self._playback_timer.stop()
        self._set_playback_state(False)
        self._update_playback_button_label()

    def _update_playback_button_label(self) -> None:
        if self.is_playing:
            label = "Pause"
        elif self.observation_count == self.maximum_observation_count:
            label = "Restart"
        else:
            label = "Start"
        self.playback_button.label.set_text(translate(label, self.language))
        self.figure.canvas.draw_idle()

    def set_language(self, language) -> None:
        """Translate the current view while retaining filters, caches and limits."""
        self.language = normalize_language(language)
        localize_figure(self.figure, self.language)
        self.figure.canvas.draw_idle()

    def _update_density_grids(self) -> None:
        for parameter_name, spec in self._specs_by_name.items():
            updates = tuple(
                prior_posterior.PosteriorUpdate(
                    update.observation_count,
                    update.samples_by_parameter[parameter_name],
                )
                for update in self._updates_by_count.values()
            )
            self._x_values_by_name[parameter_name] = (
                prior_posterior._build_density_grid(spec, self.priors, updates)
            )

    def _draw(self) -> None:
        self._draw_trajectory()
        metrics = analysis_metrics_at(
            self.trajectory,
            self._updates_by_count,
            self.observation_count,
            forecast_metrics_by_count=self._forecast_metrics_by_count,
        )
        if self.parameter_group == "metrics":
            self._draw_metrics()
        elif self._posterior_display_mode == "expanded":
            for group, axes in self.posterior_axes_by_group.items():
                for index, (axis, parameter_name) in enumerate(
                    zip(axes, PARAMETER_GROUPS[group], strict=True)
                ):
                    self._draw_posterior(
                        axis,
                        parameter_name,
                        show_legend_axis=(group == "motion" and index == 0),
                    )
        else:
            for axis, parameter_name in zip(
                self.posterior_axes,
                self.parameter_names,
                strict=True,
            ):
                self._draw_posterior(axis, parameter_name)
        self.figure.suptitle(
            _posterior_dashboard_title(
                self.observation_count,
                self._updates_by_count.get(self.observation_count),
            ),
            fontsize=15,
            fontweight="bold",
        )
        if self.language != "en":
            localize_figure(self.figure, self.language)
        self.figure.canvas.draw_idle()
        if self._on_state_change is not None:
            self._on_state_change(
                self.trajectory.reference_state_at(
                    self.observation_count,
                    coordinate_display_mode=self.coordinate_display_mode,
                )
            )
        if self._on_metrics_change is not None:
            self._on_metrics_change(metrics)
        if self._on_medians_change is not None:
            self._on_medians_change(
                posterior_medians_at(self._updates_by_count, self.observation_count)
            )
        if self._on_radar_association_change is not None:
            self._on_radar_association_change(
                radar_association_diagnostics_at(
                    self._updates_by_count,
                    self.observation_count,
                )
            )

    def _set_metric_display_options(self, options) -> None:
        if options is None:
            return
        if set(options).difference(METRIC_DISPLAY_FIELDS):
            raise ValueError("Unknown metric display option.")
        if any(not isinstance(value, (bool, np.bool_)) for value in options.values()):
            raise ValueError("Metric display options must be boolean values.")
        self.metric_display_options.update(
            {name: bool(value) for name, value in options.items()}
        )

    def _metric_history(self):
        counts = np.arange(1, self.maximum_observation_count + 1)
        times = self.trajectory.reference_time_seconds[: self.maximum_observation_count]
        timed = np.all(np.isfinite(times)) and np.all(np.diff(times) > 0)
        origins = times - times[0] if timed else counts
        histories = {field: np.full(len(counts), np.nan) for field in METRIC_CURVES}
        for count, metrics in self._forecast_metrics_by_count.items():
            forecast = self._updates_by_count[count].forecast
            if forecast is None:
                continue
            horizon = self.prediction_count or len(forecast.median_positions)
            if (
                len(forecast.median_positions) < horizon
                or len(self.trajectory.reference_x) - count < horizon
            ):
                continue  # Keep shortened end-of-recording forecasts out of the time series.
            for metric_field, (attribute, _label, _color) in METRIC_CURVES.items():
                value = getattr(metrics, attribute)
                if value is not None:
                    histories[metric_field][count - 1] = value
        current_time = origins[max(self.observation_count - 1, 0)]
        return (
            origins,
            histories,
            current_time,
            "Forecast origin time [s]" if timed else "Observation count N",
        )

    def _selected_metric(self):
        return next(
            (
                field
                for field, enabled in self.metric_display_options.items()
                if enabled
            ),
            METRIC_DISPLAY_FIELDS[0],
        )

    def _draw_metrics(self) -> None:
        origins, histories, current_time, time_label = self._metric_history()
        options = {
            "time_label": time_label,
            "has_reference": self.trajectory.has_reference,
            "show_legend": self.show_legend,
            "follow_time": self.follow_metric_time,
            "window_width": self.metric_window_width,
            "metric_y_scale": self.metric_y_scale,
        }
        if self.single_metric_layout:
            limits = metric_plotting.draw_single_forecast_metric_history(
                self.metric_axes[0],
                origins,
                histories,
                current_time,
                metric_field=self._selected_metric(),
                **options,
            )
        else:
            limits = metric_plotting.draw_forecast_metric_history(
                self.metric_axes,
                self.metric_density_axis,
                origins,
                histories,
                current_time,
                display_options=self.metric_display_options,
                **options,
            )
            self._layout.show_metric_density_axis = (
                self.metric_density_axis.get_visible()
            )
        self._layout.metric_value_limits = limits
        self._layout.metric_display_limits.clear()

    def _displayed_observed_positions(self) -> np.ndarray:
        """Return inferred track positions when the active update supplies them."""
        update = self._updates_by_count.get(self.observation_count)
        if update is not None and update.tracked_positions is not None:
            return update.tracked_positions
        count = self.observation_count or len(self.trajectory.observed_x)
        return np.column_stack(
            (
                self.trajectory.observed_x[:count],
                self.trajectory.observed_y[:count],
            )
        )

    def _draw_trajectory(self) -> None:
        axis = self.trajectory_axis
        view_limits = None
        if (
            self._trajectory_has_been_drawn
            and not self._reset_trajectory_view_for_coordinate_change
        ):
            view_limits = (axis.get_xlim(), axis.get_ylim())
        axis.clear()
        reference_x, reference_y = self._display_coordinates(
            self.trajectory.reference_x,
            self.trajectory.reference_y,
        )
        displayed_positions = self._displayed_observed_positions()
        observed_x, observed_y = self._display_coordinates(
            displayed_positions[:, 0],
            displayed_positions[:, 1],
        )
        if self.show_reference_trajectory:
            axis.plot(
                reference_x,
                reference_y,
                color="#9CA3AF",
                linestyle="--",
                linewidth=1.5,
                label="Reference trajectory",
                marker="o" if self.show_reference_points else "None",
                markersize=3,
                zorder=1,
            )
        if self.observation_count > 0:
            observed_slice = slice(0, self.observation_count)
            if self.show_observed_trajectory:
                axis.plot(
                    observed_x[observed_slice],
                    observed_y[observed_slice],
                    color="#24557A",
                    linewidth=2.2,
                    label="Observations through N",
                    zorder=2,
                )
            current_index = self.observation_count - 1
            if self.show_current_position:
                axis.plot(
                    observed_x[current_index],
                    observed_y[current_index],
                    marker="o",
                    markersize=7,
                    linestyle="none",
                    color="#D97706",
                    label="Current position",
                    zorder=3,
                )
        forecast_legend_handles = self._draw_forecast(axis)
        x_label, y_label, spatial_aspect = self._coordinate_display_spec()
        axis.set_xlabel(x_label, fontsize=11)
        axis.set_ylabel(y_label, fontsize=11)
        axis.grid(alpha=0.25, linewidth=0.8)
        axis.tick_params(labelsize=10)
        axis.set_aspect(spatial_aspect, adjustable="datalim")
        if self.coordinate_display_mode == "gps":
            axis.ticklabel_format(style="plain", useOffset=False)
        if view_limits is not None:
            axis.set_xlim(view_limits[0])
            axis.set_ylim(view_limits[1])
        self._center_trajectory_on_ship()
        self._trajectory_has_been_drawn = True
        self._reset_trajectory_view_for_coordinate_change = False
        if self.show_legend:
            handles, labels = axis.get_legend_handles_labels()
            handles.extend(forecast_legend_handles)
            labels.extend(handle.get_label() for handle in forecast_legend_handles)
            axis.legend(
                handles,
                labels,
                loc="upper right",
                fontsize=9,
                framealpha=0.9,
            )

    def _follow_ship_changed(self, _label) -> None:
        """Focus the ship view or restore the complete recorded trajectory."""
        if self.follow_checkbox.get_status()[0]:
            self._follow_ship_view_needs_focus = True
            self._center_trajectory_on_ship()
        else:
            self._follow_ship_view_needs_focus = False
            self._trajectory_has_been_drawn = False
            self._draw_trajectory()
        self.figure.canvas.draw_idle()

    def _settings_visibility_changed(self, _label) -> None:
        """Apply and report the settings visibility selected in the footer."""
        visible = self.settings_checkbox.get_status()[0]
        self.set_posterior_display_mode("compact" if visible else "expanded")
        self._on_settings_visibility_change(visible)

    def _center_trajectory_on_ship(self) -> None:
        """Translate the current viewport; preserve its spans and axis directions."""
        self.trajectory_axis._follow_ship = self.follow_checkbox.get_status()[0]
        if not self.follow_checkbox.get_status()[0] or self.observation_count == 0:
            return
        axis = self.trajectory_axis
        position = self._displayed_observed_positions()[-1]
        position_x, position_y = self._display_coordinates(
            np.asarray([position[0]]),
            np.asarray([position[1]]),
        )
        if self._follow_ship_view_needs_focus:
            self._set_focused_ship_view(position)
            self._follow_ship_view_needs_focus = False
            return
        for get_limits, set_limits, position in (
            (axis.get_xlim, axis.set_xlim, position_x[0]),
            (axis.get_ylim, axis.set_ylim, position_y[0]),
        ):
            lower, upper = get_limits()
            half_span = (upper - lower) / 2.0
            set_limits(position - half_span, position + half_span)

    def _set_focused_ship_view(self, position) -> None:
        """Show a fixed real-world window around the current ship position."""
        half_span_meters = self.follow_ship_view_span_m / 2.0
        axes_position = self.trajectory_axis.get_position(original=True)
        box_ratio = (axes_position.height * self.figure.get_figheight()) / (
            axes_position.width * self.figure.get_figwidth()
        )
        half_width = half_span_meters / box_ratio
        half_height = half_span_meters
        current_x, current_y = position
        x_values, _ = self._display_coordinates(
            np.asarray([current_x - half_width, current_x + half_width]),
            np.asarray([current_y, current_y]),
        )
        _, y_values = self._display_coordinates(
            np.asarray([current_x, current_x]),
            np.asarray([current_y - half_height, current_y + half_height]),
        )
        for get_limits, set_limits, values in (
            (self.trajectory_axis.get_xlim, self.trajectory_axis.set_xlim, x_values),
            (self.trajectory_axis.get_ylim, self.trajectory_axis.set_ylim, y_values),
        ):
            lower, upper = sorted(map(float, values))
            current_lower, current_upper = get_limits()
            if current_lower > current_upper:
                set_limits(upper, lower)
            else:
                set_limits(lower, upper)

    def _draw_forecast(self, axis) -> list:
        """Draw the selected forecast and its posterior-predictive regions."""
        update = self._updates_by_count.get(self.observation_count)
        forecast = None if update is None else update.forecast
        title = "Ship movement"
        legend_handles = []
        if forecast is not None:
            origin_position = self._displayed_observed_positions()[-1]
            origin_x, origin_y = self._display_coordinates(
                np.asarray([origin_position[0]]),
                np.asarray([origin_position[1]]),
            )
            origin = np.array([origin_x[0], origin_y[0]])
            median_x, median_y = self._display_coordinates(
                forecast.median_positions[:, 0], forecast.median_positions[:, 1]
            )
            region_probabilities = tuple(
                probability
                for probability, enabled in (
                    (0.5, self.show_prediction_region_50),
                    (0.9, self.show_prediction_region_90),
                    (0.99, self.show_prediction_region_99),
                )
                if enabled
            )
            display_sample_positions = None
            if self.show_sample_trajectories and forecast.sample_positions.size:
                display_sample_positions = np.empty_like(forecast.sample_positions)
                for time_index in range(forecast.sample_positions.shape[1]):
                    sample_x, sample_y = self._display_coordinates(
                        forecast.sample_positions[:, time_index, 0],
                        forecast.sample_positions[:, time_index, 1],
                    )
                    display_sample_positions[:, time_index] = np.column_stack(
                        (sample_x, sample_y)
                    )

            if (
                self.prediction_region_style != "none"
                and region_probabilities
                and forecast.posterior_positions.shape[0] >= 2
            ):
                display_posterior_positions = np.empty_like(
                    forecast.posterior_positions
                )
                for time_index in range(forecast.posterior_positions.shape[1]):
                    posterior_x, posterior_y = self._display_coordinates(
                        forecast.posterior_positions[:, time_index, 0],
                        forecast.posterior_positions[:, time_index, 1],
                    )
                    display_posterior_positions[:, time_index] = np.column_stack(
                        (posterior_x, posterior_y)
                    )
                display_posterior_draws = (
                    display_posterior_positions[:, :, 0],
                    display_posterior_positions[:, :, 1],
                )
                if self.prediction_region_style == "ellipses":
                    legend_handles = prediction_plotting._draw_prediction_regions(
                        axis,
                        display_posterior_draws,
                        np.concatenate(([0.0], forecast.time_offsets_seconds)),
                        annotate_time=False,
                        region_probabilities=region_probabilities,
                    )
                elif self.prediction_region_style == "density_contours":
                    legend_handles = (
                        prediction_plotting._draw_prediction_density_contours(
                            axis,
                            display_posterior_draws,
                            np.concatenate(([0.0], forecast.time_offsets_seconds)),
                            annotate_time=False,
                            region_probabilities=region_probabilities,
                        )
                    )
                elif self.prediction_region_style == "horizon_density_contours":
                    legend_handles = (
                        prediction_plotting._draw_horizon_prediction_density_contours(
                            axis,
                            display_posterior_draws,
                            region_probabilities=region_probabilities,
                        )
                    )
                elif self.prediction_region_style == "density_regions":
                    legend_handles = (
                        prediction_plotting._draw_prediction_density_regions(
                            axis,
                            display_posterior_draws,
                            np.concatenate(([0.0], forecast.time_offsets_seconds)),
                            annotate_time=False,
                            region_probabilities=region_probabilities,
                        )
                    )
                else:
                    legend_handles = (
                        prediction_plotting._draw_horizon_prediction_density_regions(
                            axis,
                            display_posterior_draws,
                            region_probabilities=region_probabilities,
                        )
                    )
            # Only the rendered start changes; cached forecast draws stay intact.
            for index, positions in enumerate(
                forecast.sample_positions if self.show_sample_trajectories else ()
            ):
                if display_sample_positions is None:
                    sample_x, sample_y = self._display_coordinates(
                        positions[:, 0], positions[:, 1]
                    )
                else:
                    sample_x = display_sample_positions[index, :, 0]
                    sample_y = display_sample_positions[index, :, 1]
                path = np.column_stack((sample_x, sample_y))
                if self.connect_sample_trajectories:
                    path = np.vstack((origin, path))
                elif forecast.sample_origin_positions is not None:
                    sample_origin = forecast.sample_origin_positions[index]
                    start_x, start_y = self._display_coordinates(
                        sample_origin[:1], sample_origin[1:]
                    )
                    path = np.vstack(([start_x[0], start_y[0]], path))
                axis.plot(
                    path[:, 0],
                    path[:, 1],
                    color="#DC2626",
                    alpha=0.14,
                    linewidth=0.9,
                    zorder=2,
                    label=(
                        "Possible future trajectories "
                        f"(n = {len(forecast.sample_positions)})"
                    )
                    if index == 0
                    else "_nolegend_",
                )
            if self.show_median_forecast:
                axis.plot(
                    median_x,
                    median_y,
                    color="#DC2626",
                    linewidth=2.2,
                    linestyle="--",
                    marker="o" if self.show_forecast_points else "None",
                    markersize=3,
                    zorder=4,
                    label="Forecast (median)",
                )
            if self.show_mean_forecast:
                if forecast.mean_positions is not None:
                    mean_x, mean_y = self._display_coordinates(
                        forecast.mean_positions[:, 0], forecast.mean_positions[:, 1]
                    )
                    axis.plot(
                        mean_x,
                        mean_y,
                        color="#B91C1C",
                        linewidth=2.2,
                        linestyle="-",
                        marker="o" if self.show_forecast_points else "None",
                        markersize=3,
                        zorder=4,
                        label="Forecast (mean)",
                    )
                else:
                    axis.text(
                        0.02,
                        0.02,
                        "Mean forecast unavailable: no posterior draws.",
                        transform=axis.transAxes,
                        fontsize=8,
                        va="bottom",
                    )
            title += f" · Forecast +{forecast.time_offsets_seconds[-1]:g} s"
        elif self.prediction_count:
            message = (
                "End of recorded trajectory: no further forecast times."
                if self.observation_count == self.trajectory.reference_x.size
                else f"Forecast from N = {self.minimum_posterior_observation_count}"
            )
            axis.text(
                0.02,
                0.02,
                message,
                transform=axis.transAxes,
                fontsize=8,
                va="bottom",
                wrap=True,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
        axis.set_title(
            ""
            if self.single_metric_layout and self.parameter_group == "metrics"
            else title,
            fontsize=13,
            pad=10,
        )
        return legend_handles

    def set_display_options(
        self,
        *,
        show_legend,
        show_reference_trajectory,
        show_observed_trajectory,
        show_current_position,
        show_sample_trajectories,
        show_median_forecast,
        show_prediction_region_50,
        show_prediction_region_90,
        show_mean_forecast=None,
        show_prediction_region_99=None,
        show_reference_points=None,
        show_forecast_points=None,
        connect_sample_trajectories=None,
        prediction_region_style=None,
        follow_ship_view_span_m=None,
        metric_display_options=None,
        follow_metric_time=None,
        metric_window_width=None,
    ) -> None:
        """Apply presentation-only toggles without loading another update."""
        self._set_metric_display_options(metric_display_options)
        window_width = (
            self.metric_window_width
            if metric_window_width is None
            else numeric_validation.validate_positive_finite(
                "metric_window_width", metric_window_width
            )
        )
        options = {
            "show_legend": show_legend,
            "show_reference_trajectory": show_reference_trajectory,
            "show_observed_trajectory": show_observed_trajectory,
            "show_current_position": show_current_position,
            "show_sample_trajectories": show_sample_trajectories,
            "show_median_forecast": show_median_forecast,
            "show_prediction_region_50": show_prediction_region_50,
            "show_prediction_region_90": show_prediction_region_90,
        }
        if connect_sample_trajectories is not None:
            options["connect_sample_trajectories"] = connect_sample_trajectories
        if show_mean_forecast is not None:
            options["show_mean_forecast"] = show_mean_forecast
        if show_prediction_region_99 is not None:
            options["show_prediction_region_99"] = show_prediction_region_99
        if show_reference_points is not None:
            options["show_reference_points"] = show_reference_points
        if show_forecast_points is not None:
            options["show_forecast_points"] = show_forecast_points
        if follow_metric_time is not None:
            options["follow_metric_time"] = follow_metric_time
        if any(not isinstance(value, (bool, np.bool_)) for value in options.values()):
            raise ValueError("Display options must be boolean values.")
        for name, value in options.items():
            if name == "show_reference_trajectory":
                value = value and self.trajectory.has_reference
            setattr(self, name, bool(value))
        if prediction_region_style is not None:
            self.prediction_region_style = normalize_prediction_region_style(
                prediction_region_style
            )
        if follow_ship_view_span_m is not None:
            self.follow_ship_view_span_m = _validate_follow_ship_view_span_m(
                follow_ship_view_span_m
            )
            if self.follow_checkbox.get_status()[0]:
                self._follow_ship_view_needs_focus = True
        self.metric_window_width = window_width
        self._draw()

    def set_metric_y_scale(self, scale) -> None:
        """Rescale cached metric curves without advancing or pausing playback."""
        scale = metric_plotting.validate_metric_y_scale(scale)
        if scale == self.metric_y_scale:
            return
        self.metric_y_scale = scale
        if self.parameter_group == "metrics":
            self._draw_metrics()
            localize_figure(self.figure, self.language)
            self.figure.canvas.draw_idle()

    def set_coordinate_display_mode(self, coordinate_display_mode) -> None:
        """Redraw cached spatial results in a new unit without another inference run."""
        coordinate_display_mode = normalize_coordinate_display_mode(
            coordinate_display_mode
        )
        if coordinate_display_mode == self.coordinate_display_mode:
            return
        previous_mode = self.coordinate_display_mode
        self.coordinate_display_mode = coordinate_display_mode
        try:
            self._validate_coordinate_display_mode()
        except Exception:
            self.coordinate_display_mode = previous_mode
            raise
        self._reset_trajectory_view_for_coordinate_change = True
        self._follow_ship_view_needs_focus = self.follow_checkbox.get_status()[0]
        self._draw_trajectory()
        self.figure.canvas.draw_idle()
        if self._on_state_change is not None:
            self._on_state_change(
                self.trajectory.reference_state_at(
                    self.observation_count,
                    coordinate_display_mode=self.coordinate_display_mode,
                )
            )

    def _validate_coordinate_display_mode(self) -> None:
        if self.coordinate_display_mode == "gps" and (
            self.trajectory.reference_longitude is None
            or self.trajectory.reference_latitude is None
        ):
            raise ValueError(
                "GPS coordinate display requires reference_longitude and "
                "reference_latitude."
            )

    def _display_coordinates(self, x_meters, y_meters):
        """Convert local metre coordinates only at the presentation boundary."""
        if self.coordinate_display_mode == "m":
            return x_meters, y_meters
        if self.coordinate_display_mode == "km":
            return (
                x_meters / coordinates.METERS_PER_KILOMETER,
                y_meters / coordinates.METERS_PER_KILOMETER,
            )
        return coordinates.local_to_gps_coordinates(
            x_meters,
            y_meters,
            self.trajectory.reference_longitude,
            self.trajectory.reference_latitude,
        )

    def _coordinate_display_spec(self):
        """Return readable labels and spatial scaling for the active display mode."""
        if self.coordinate_display_mode == "m":
            return "Easting x [m]", "Northing y [m]", 1.0
        if self.coordinate_display_mode == "km":
            return "Easting x [km]", "Northing y [km]", 1.0
        return (
            "Longitude [°]",
            "Latitude [°]",
            float(1.0 / np.cos(np.radians(self.trajectory.reference_latitude))),
        )

    def _draw_posterior(
        self,
        axis,
        parameter_name,
        *,
        show_legend_axis=None,
    ) -> None:
        axis.clear()
        spec = self._specs_by_name[parameter_name]
        x_values = self._x_values_by_name[parameter_name]
        prior_density = prior_posterior.evaluate_prior_density(
            spec,
            self.priors,
            x_values,
        )
        axis.plot(
            x_values,
            prior_density,
            color=prior_posterior.PRIOR_COLOR,
            linestyle="--",
            linewidth=1.6,
            label="Initial prior",
        )
        minimum_posterior_observation_count = max(
            self.minimum_posterior_observation_count,
            PARAMETER_POSTERIOR_MINIMUM_OBSERVATION_COUNTS.get(parameter_name, 0),
        )
        posterior_available = (
            self.observation_count >= minimum_posterior_observation_count
        )
        if posterior_available:
            samples = self._updates_by_count[
                self.observation_count
            ].samples_by_parameter[parameter_name]
            posterior_density = prior_posterior.evaluate_posterior_density(
                spec,
                samples,
                x_values,
            )
            axis.plot(
                x_values,
                posterior_density,
                color=prior_posterior.POSTERIOR_COLOR,
                linewidth=1.9,
                label="Posterior density",
            )
            axis.fill_between(
                x_values,
                posterior_density,
                color=prior_posterior.POSTERIOR_FILL_COLOR,
                alpha=0.18,
            )
        elif self.observation_count > 0:
            axis.text(
                0.5,
                0.88,
                (f"Posterior available from N = {minimum_posterior_observation_count}"),
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=9,
                color="0.35",
            )
        title = spec.title
        if parameter_name in PARAMETER_PRIOR_TITLES:
            title = (
                PARAMETER_POSTERIOR_TITLES[parameter_name]
                if posterior_available
                else PARAMETER_PRIOR_TITLES[parameter_name]
            )
        axis.set_title(title, fontsize=11, pad=6)
        axis.set_xlabel(spec.x_label, fontsize=10)
        axis.set_ylabel("Density", fontsize=10)
        if parameter_name in NOISE_PARAMETER_NAMES:
            axis.set_xscale("log")
            axis.xaxis.set_major_formatter(FuncFormatter(_format_decimal_log_tick))
        axis.set_xlim(float(x_values[0]), float(x_values[-1]))
        if spec.support == "circular":
            axis.set_xticks([-180.0, -90.0, 0.0, 90.0, 180.0])
        axis.set_ylim(bottom=0.0)
        axis.grid(alpha=0.25, linewidth=0.8)
        axis.tick_params(labelsize=9)
        if show_legend_axis is None:
            show_legend_axis = axis is self.posterior_axes[0]
        if self.show_legend and show_legend_axis:
            axis.legend(loc="upper right", fontsize=8, framealpha=0.9)


def create_sequential_posterior_dashboard_figure(
    trajectory,
    priors,
    update_loader=None,
    *,
    maximum_observation_count,
    minimum_posterior_observation_count=1,
    show_legend=True,
    playback_interval_ms=DEFAULT_PLAYBACK_INTERVAL_MS,
    figure=None,
    request_update=None,
    prediction_count=0,
    coordinate_display_mode="m",
    show_reference_trajectory=True,
    show_reference_points=False,
    show_observed_trajectory=True,
    show_current_position=True,
    show_sample_trajectories=True,
    connect_sample_trajectories=False,
    show_median_forecast=False,
    show_mean_forecast=True,
    show_forecast_points=True,
    show_prediction_region_50=True,
    show_prediction_region_90=True,
    show_prediction_region_99=False,
    prediction_region_style="funnel",
    follow_ship_view_span_m=FOLLOW_SHIP_VIEW_SPAN_METERS,
    metric_display_options=None,
    follow_metric_time=False,
    metric_window_width=DEFAULT_METRIC_WINDOW_WIDTH,
    single_metric_layout=False,
    on_state_change=None,
    on_metrics_change=None,
    on_medians_change=None,
    on_radar_association_change=None,
    settings_visible=True,
    on_settings_visibility_change=None,
    on_playback_change=None,
):
    """Create a dashboard, optionally using an embedded canvas and async requests.

    With ``request_update``, deliver results via ``navigator.accept_update`` on
    the UI thread. Otherwise ``update_loader`` is called synchronously as before.
    Attach an embedded canvas to ``figure`` before calling this factory so its
    playback timer uses the host GUI's event loop.
    """
    if not isinstance(trajectory, PosteriorDashboardTrajectory):
        raise TypeError("trajectory must be a PosteriorDashboardTrajectory.")
    if not isinstance(priors, bayesian_model.BayesianCTRVPriors):
        raise TypeError("priors must be a BayesianCTRVPriors instance.")
    if request_update is None and not callable(update_loader):
        raise TypeError("update_loader must be callable for synchronous navigation.")
    if request_update is not None and not callable(request_update):
        raise TypeError("request_update must be callable.")
    if (
        isinstance(maximum_observation_count, bool)
        or not isinstance(maximum_observation_count, int)
        or not 1 <= maximum_observation_count <= trajectory.reference_x.size
    ):
        raise ValueError("maximum_observation_count must fit within the trajectory.")
    if (
        isinstance(minimum_posterior_observation_count, bool)
        or not isinstance(minimum_posterior_observation_count, (int, np.integer))
        or not 1 <= minimum_posterior_observation_count <= maximum_observation_count
    ):
        raise ValueError(
            "minimum_posterior_observation_count must fit within the dashboard."
        )
    minimum_posterior_observation_count = int(minimum_posterior_observation_count)
    if (
        isinstance(playback_interval_ms, bool)
        or not isinstance(playback_interval_ms, (int, np.integer))
        or playback_interval_ms < 1
    ):
        raise ValueError("playback_interval_ms must be a positive integer.")
    playback_interval_ms = int(playback_interval_ms)
    if not isinstance(settings_visible, (bool, np.bool_)):
        raise ValueError("settings_visible must be a boolean value.")
    if on_settings_visibility_change is not None and not callable(
        on_settings_visibility_change
    ):
        raise TypeError("on_settings_visibility_change must be callable or None.")
    prediction_count = numeric_validation.validate_non_negative_integer(
        "prediction_count",
        prediction_count,
    )

    if figure is None:
        figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(
        3,
        3,
        left=0.06,
        right=0.98,
        width_ratios=(1.25, 0.5, 0.5),
        wspace=0.28,
    )
    trajectory_axis = figure.add_subplot(grid[:, 0])
    posterior_axes_by_group = {
        "motion": tuple(figure.add_subplot(grid[row, 1]) for row in range(3)),
        "noise": tuple(figure.add_subplot(grid[row, 2]) for row in range(3)),
    }
    posterior_axes = posterior_axes_by_group["motion"]
    navigator = PosteriorDashboardNavigator(
        figure,
        trajectory_axis,
        posterior_axes,
        trajectory,
        priors,
        update_loader,
        maximum_observation_count=maximum_observation_count,
        minimum_posterior_observation_count=minimum_posterior_observation_count,
        show_legend=show_legend,
        playback_interval_ms=playback_interval_ms,
        request_update=request_update,
        prediction_count=prediction_count,
        coordinate_display_mode=coordinate_display_mode,
        posterior_axes_by_group=posterior_axes_by_group,
        show_reference_trajectory=show_reference_trajectory,
        show_reference_points=show_reference_points,
        show_observed_trajectory=show_observed_trajectory,
        show_current_position=show_current_position,
        show_sample_trajectories=show_sample_trajectories,
        connect_sample_trajectories=connect_sample_trajectories,
        show_median_forecast=show_median_forecast,
        show_mean_forecast=show_mean_forecast,
        show_forecast_points=show_forecast_points,
        show_prediction_region_50=show_prediction_region_50,
        show_prediction_region_90=show_prediction_region_90,
        show_prediction_region_99=show_prediction_region_99,
        prediction_region_style=prediction_region_style,
        follow_ship_view_span_m=follow_ship_view_span_m,
        metric_display_options=metric_display_options,
        follow_metric_time=follow_metric_time,
        metric_window_width=metric_window_width,
        single_metric_layout=single_metric_layout,
        on_state_change=on_state_change,
        on_metrics_change=on_metrics_change,
        on_medians_change=on_medians_change,
        on_radar_association_change=on_radar_association_change,
        settings_visible=bool(settings_visible),
        on_settings_visibility_change=on_settings_visibility_change,
        on_playback_change=on_playback_change,
    )
    return figure, navigator


def create_posterior_dashboard_loader(
    trajectory_data,
    *,
    experiment,
    priors,
    vi_config,
    mcmc_config,
    smc_config,
    initialize_online_filter=None,
    fit_batch_model=None,
):
    """Create the selected batch or online posterior-update loader."""
    if not isinstance(experiment, PosteriorDashboardConfig):
        raise TypeError("experiment must be a PosteriorDashboardConfig instance.")
    if not isinstance(priors, bayesian_model.BayesianCTRVPriors):
        raise TypeError("priors must be a BayesianCTRVPriors instance.")
    inference_mode, inference_method = inference.normalize_inference_method(
        experiment.inference_method,
        online_inference_methods=inference.CTRV_ONLINE_INFERENCE_METHODS,
    )
    online_mode = inference_mode == "online"
    trajectory, time_seconds, maximum_observation_count = (
        _prepare_posterior_dashboard_trajectory(
            trajectory_data,
            experiment=experiment,
            reserve_prediction=not online_mode,
        )
    )
    selected_positions = _select_trajectory_rows_at_interval(
        trajectory_data.iloc[experiment.start_index :],
        experiment.observation_interval_seconds,
    ).reset_index(drop=True)
    measurement_covariances = observations_io.position_measurement_covariances(
        selected_positions
    )

    def input_metadata(count):
        if not {"cycle_counter", "detection_id"}.issubset(selected_positions):
            return {}
        row = selected_positions.iloc[count - 1]
        return dict(
            radar_tracking_active=True,
            associated_input=True,
            radar_cycle_counter=int(row["cycle_counter"]),
            radar_detection_id=int(row["detection_id"]),
            radar_measurement_covariance=None
            if measurement_covariances is None
            else measurement_covariances[count - 1],
            tracked_positions=np.column_stack(
                (trajectory.observed_x[:count], trajectory.observed_y[:count])
            ),
        )

    specs = tuple(
        prior_posterior.build_parameter_spec(parameter_name, priors)
        for parameter_name in PARAMETER_NAMES
    )

    def load_prior_predictive_update(observation_count, *, draw_count):
        origin_time = time_seconds[observation_count - 1]
        future_times = time_seconds[
            observation_count : observation_count + experiment.prediction_count
        ]
        sampling_times = future_times
        if sampling_times.size == 0:
            fallback_interval_seconds = experiment.observation_interval_seconds
            if fallback_interval_seconds is None:
                fallback_interval_seconds = time_seconds[-1] - time_seconds[-2]
            sampling_times = np.asarray([origin_time + fallback_interval_seconds])
        fit_runtime_started = perf_counter()
        if measurement_covariances is None:
            fit = batch_inference.forecast_ctrv_prior_predictive(
                x_at_origin=trajectory.observed_x[observation_count - 1],
                y_at_origin=trajectory.observed_y[observation_count - 1],
                origin_time_seconds=origin_time,
                future_time_seconds=sampling_times,
                priors=priors,
                draw_count=draw_count,
                seed=experiment.inference_seed,
            )
        else:
            # Reuse the existing covariance-aware single-fix prior initialization.
            prior_tracker = BR24BayesianRadarTracker.initialize_position(
                origin_time,
                np.array(
                    [
                        trajectory.observed_x[observation_count - 1],
                        trajectory.observed_y[observation_count - 1],
                    ]
                ),
                measurement_covariances[observation_count - 1],
                priors=priors,
                inference_method=inference_method,
                observation_count=experiment.batch_observation_count,
                vi_config={"draws": draw_count},
                mcmc_config={"draws": draw_count},
                seed=experiment.inference_seed,
            )
            fit = prior_tracker.filter.forecast(
                sampling_times, seed=1_000_000 + experiment.inference_seed
            )
        fit_runtime_seconds = perf_counter() - fit_runtime_started
        return PosteriorDashboardUpdate(
            observation_count=observation_count,
            fit_runtime_seconds=fit_runtime_seconds if future_times.size else 0.0,
            samples_by_parameter=_extract_dashboard_samples(fit, specs),
            forecast=(
                _extract_dashboard_forecast(
                    fit,
                    future_times - origin_time,
                    experiment.prediction_sample_count,
                )
                if future_times.size
                else None
            ),
            is_prior_predictive=True,
            **input_metadata(observation_count),
        )

    if online_mode:
        if not isinstance(smc_config, smc.SequentialMonteCarloCTRVConfig):
            raise TypeError(
                "smc_config must be a SequentialMonteCarloCTRVConfig instance."
            )
        minimum_observation_count = 1
        if initialize_online_filter is None:
            initialize_online_filter = smc.SequentialMonteCarloCTRVFilter.initialize
        if not callable(initialize_online_filter):
            raise TypeError("initialize_online_filter must be callable.")
        online_filter = initialize_online_filter(
            time_seconds[:minimum_observation_count],
            trajectory.observed_x[:minimum_observation_count],
            trajectory.observed_y[:minimum_observation_count],
            priors=priors,
            config=smc_config,
            seed=experiment.inference_seed,
            **(
                {"initial_measurement_covariance": measurement_covariances[0]}
                if measurement_covariances is not None
                else {}
            ),
        )

        def load_online_update(observation_count):
            _validate_update_observation_count(
                observation_count,
                minimum=minimum_observation_count,
                maximum=maximum_observation_count,
            )
            if observation_count < online_filter.processed_observation_count:
                raise ValueError("The online update loader cannot move backward.")
            fit_runtime_started = perf_counter()
            while online_filter.processed_observation_count < observation_count:
                index = online_filter.processed_observation_count
                online_filter.update(
                    time_seconds[index],
                    trajectory.observed_x[index],
                    trajectory.observed_y[index],
                    **(
                        {"measurement_covariance": measurement_covariances[index]}
                        if measurement_covariances is not None
                        else {}
                    ),
                )
            fit_runtime_seconds = perf_counter() - fit_runtime_started
            fit = online_filter.sample_current_posterior(seed=experiment.inference_seed)
            future_times = time_seconds[
                observation_count : observation_count + experiment.prediction_count
            ]
            forecast = None
            if future_times.size:
                forecast_runtime_started = perf_counter()
                forecast_fit = online_filter.forecast(
                    future_times,
                    seed=1_000_000 + experiment.inference_seed,
                )
                fit_runtime_seconds += perf_counter() - forecast_runtime_started
                forecast = _extract_dashboard_forecast(
                    forecast_fit,
                    future_times - time_seconds[observation_count - 1],
                    experiment.prediction_sample_count,
                )
            return PosteriorDashboardUpdate(
                observation_count=observation_count,
                fit_runtime_seconds=fit_runtime_seconds,
                samples_by_parameter=_extract_dashboard_samples(fit, specs),
                effective_sample_size=online_filter.effective_sample_size,
                particle_count=smc_config.particle_count,
                resample_count=online_filter.resample_count,
                predictive_log_density=getattr(
                    online_filter, "last_log_predictive_density", None
                ),
                forecast=forecast,
                **input_metadata(observation_count),
            )

        return (
            trajectory,
            maximum_observation_count,
            minimum_observation_count,
            load_online_update,
        )

    batch_observation_count = experiment.batch_observation_count
    minimum_observation_count = 1
    batch_trajectory_data = _select_trajectory_rows_at_interval(
        trajectory_data.iloc[experiment.start_index :],
        experiment.observation_interval_seconds,
    ).reset_index(drop=True)
    selected_config = dict(vi_config if inference_method == "vi" else mcmc_config)
    if fit_batch_model is None:
        fit_batch_model = batch_inference.fit_bayesian_ctrv_model
    if not callable(fit_batch_model):
        raise TypeError("fit_batch_model must be callable.")

    def load_batch_update(observation_count):
        _validate_update_observation_count(
            observation_count,
            minimum=minimum_observation_count,
            maximum=maximum_observation_count,
        )
        if observation_count < bayesian_model.MIN_OBSERVATION_COUNT:
            return load_prior_predictive_update(
                observation_count,
                draw_count=selected_config.get(
                    "draws",
                    selected_config.get("chains", 1)
                    * selected_config.get("iter_sampling", 1_000),
                ),
            )

        fit_observation_count = min(observation_count, batch_observation_count)
        window_start_index = observation_count - fit_observation_count
        window = observation_window.prepare_processed_trajectory_window(
            batch_trajectory_data,
            observation_count=fit_observation_count,
            prediction_count=max(
                1,
                min(experiment.prediction_count, len(time_seconds) - observation_count),
            ),
            start_index=window_start_index,
        )
        position_observations = bayesian_model.PositionObservations(
            time_seconds=window.time_seconds[window.observed_slice],
            x_meters=trajectory.observed_x[window_start_index:observation_count],
            y_meters=trajectory.observed_y[window_start_index:observation_count],
            position_noise_std_m=experiment.position_noise_std_m,
            noise_seed=experiment.position_noise_seed,
            measurement_covariances=None
            if measurement_covariances is None
            else measurement_covariances[window_start_index:observation_count],
        )
        fit_runtime_started = perf_counter()
        fit = fit_batch_model(
            window,
            priors=priors,
            position_observations=position_observations,
            inference_method=inference_method,
            seed=experiment.inference_seed,
            **selected_config,
        )
        fit_runtime_seconds = perf_counter() - fit_runtime_started
        return PosteriorDashboardUpdate(
            observation_count=observation_count,
            fit_runtime_seconds=fit_runtime_seconds,
            samples_by_parameter=_extract_dashboard_samples(fit, specs),
            forecast=(
                _extract_dashboard_forecast(
                    fit,
                    window.time_seconds[window.prediction_slice]
                    - window.time_seconds[window.observation_count - 1],
                    experiment.prediction_sample_count,
                )
                if experiment.prediction_count
                else None
            ),
            **input_metadata(observation_count),
        )

    return (
        trajectory,
        maximum_observation_count,
        minimum_observation_count,
        load_batch_update,
    )


def create_br24_radar_dashboard_loader(
    input_csv,
    *,
    experiment,
    priors,
    smc_config,
    vi_config=None,
    mcmc_config=None,
):
    """Create online updates from raw BR24 cycles or associated Cartesian fixes."""
    if not isinstance(experiment, PosteriorDashboardConfig):
        raise TypeError("experiment must be a PosteriorDashboardConfig instance.")
    if not isinstance(priors, bayesian_model.BayesianCTRVPriors):
        raise TypeError("priors must be a BayesianCTRVPriors instance.")
    method = experiment.inference_method
    if method == "smc" and not isinstance(
        smc_config, smc.SequentialMonteCarloCTRVConfig
    ):
        raise TypeError("smc_config must be a SequentialMonteCarloCTRVConfig instance.")
    if experiment.position_noise_std_m != 0.0:
        raise ValueError(
            "BR24 radar tracking does not support artificial position noise."
        )
    if experiment.start_index != 0:
        raise ValueError(
            "BR24 radar tracking always starts at the lowest cycle counter."
        )
    associated_input = is_br24_associated_input(
        input_csv
    ) and not is_br24_tracking_input(input_csv)
    cycles = (
        read_br24_associated_input(input_csv)
        if associated_input
        else read_br24_tracking_input(input_csv)
    )
    reference = read_br24_tracking_reference(input_csv)
    if reference is not None:
        cycle_counters = np.asarray(
            [cycle.cycle_counter for cycle in cycles], dtype=int
        )
        cycle_times = np.asarray([cycle.time_seconds for cycle in cycles], dtype=float)
        if not np.array_equal(
            reference.cycle_counters, cycle_counters
        ) or not np.array_equal(reference.time_seconds, cycle_times):
            raise ValueError(
                "BR24 reference labels must align exactly with the radar cycles."
            )
    selected_cycles = cycles
    initial = selected_cycles[0]
    if not associated_input and not initial.detections:
        raise ValueError(
            "The earliest BR24 radar cycle has no detection to initialize."
        )
    maximum_observation_count = len(selected_cycles)
    if experiment.maximum_observation_count is not None:
        if not 1 <= experiment.maximum_observation_count <= maximum_observation_count:
            raise ValueError(
                "maximum_observation_count must fit within the BR24 cycles."
            )
        maximum_observation_count = experiment.maximum_observation_count
        selected_cycles = selected_cycles[:maximum_observation_count]
    tracker_options = dict(
        priors=priors,
        config=smc_config,
        seed=experiment.inference_seed,
        inference_method=method,
        observation_count=experiment.batch_observation_count
        if method in {"vi", "mcmc"}
        else inference.DEFAULT_CTRV_ROLLING_OBSERVATION_COUNT,
        vi_config=vi_config,
        mcmc_config=mcmc_config,
    )
    if associated_input:
        initial_detection_id = initial.detection_id
        initial_covariance = initial.measurement_covariance
        tracker = BR24BayesianRadarTracker.initialize_position(
            initial.time_seconds,
            initial.position,
            initial_covariance,
            **tracker_options,
        )
    else:
        detection = initial.detections[0]
        initial_detection_id = detection.detection_id
        initial_covariance = br24_measurement_covariance(
            range_m=detection.range_m,
            azimuth_rad=detection.azimuth_rad,
            std_range_m=detection.std_range_m,
            std_azimuth_rad=detection.std_azimuth_rad,
        )
        tracker = BR24BayesianRadarTracker.initialize(
            initial,
            initial_detection_id=initial_detection_id,
            **tracker_options,
        )
    time_seconds = np.asarray(
        [cycle.time_seconds for cycle in selected_cycles], dtype=float
    )
    initial_position = tracker.estimated_position
    observed_x = np.full(maximum_observation_count, initial_position[0])
    observed_y = np.full(maximum_observation_count, initial_position[1])
    if reference is None:
        trajectory = PosteriorDashboardTrajectory(
            observed_x,
            observed_y,
            observed_x,
            observed_y,
            reference_time_seconds=time_seconds,
            has_reference=False,
        )
    else:
        trajectory = PosteriorDashboardTrajectory(
            reference.x_meters[:maximum_observation_count],
            reference.y_meters[:maximum_observation_count],
            observed_x,
            observed_y,
            reference_speed_mps=reference.resolved_velocity_mps[
                :maximum_observation_count
            ],
            reference_heading_degrees=np.rad2deg(
                reference.resolved_yaw_rad[:maximum_observation_count]
            ),
            reference_time_seconds=reference.time_seconds[:maximum_observation_count],
            reference_turn_rate_degrees_per_second=np.rad2deg(
                reference.resolved_turn_rate_rad_s[:maximum_observation_count]
            ),
            reference_turn_rate_is_derived=reference.turn_rate_is_derived,
            reference_speed_is_derived=reference.speed_is_derived,
            reference_heading_is_derived=reference.heading_is_derived,
            reference_speed_minimum_observation_count=2
            if reference.speed_is_derived
            else 1,
            reference_heading_minimum_observation_count=2
            if reference.heading_is_derived
            else 1,
            reference_turn_rate_minimum_observation_count=(
                (3 if reference.heading_is_derived else 2)
                if reference.turn_rate_is_derived
                else 1
            ),
            has_reference=True,
        )
    specs = tuple(
        prior_posterior.build_parameter_spec(parameter_name, priors)
        for parameter_name in PARAMETER_NAMES
    )
    steps = [(initial_detection_id, None, initial_covariance)]
    tracked_positions = [initial_position]
    cached_updates = {}

    def load_radar_update(observation_count):
        _validate_update_observation_count(
            observation_count,
            minimum=1,
            maximum=maximum_observation_count,
        )
        if observation_count in cached_updates:
            return cached_updates[observation_count]
        if observation_count < len(steps):
            raise ValueError("A radar loader cannot refit an uncached past prefix.")
        fit_runtime_seconds = 0.0
        while len(steps) < observation_count:
            cycle = selected_cycles[len(steps)]
            fit_runtime_started = perf_counter()
            step = (
                tracker.process_measurement(cycle)
                if associated_input
                else tracker.process_cycle(cycle)
            )
            fit_runtime_seconds += perf_counter() - fit_runtime_started
            steps.append((step.detection_id, step.nis, step.measurement_covariance))
            tracked_positions.append(tracker.estimated_position)
        fit = tracker.filter.sample_current_posterior(seed=experiment.inference_seed)
        future_times = time_seconds[
            observation_count : observation_count + experiment.prediction_count
        ]
        forecast = None
        if future_times.size:
            forecast_runtime_started = perf_counter()
            forecast_fit = tracker.filter.forecast(
                future_times,
                seed=1_000_000 + experiment.inference_seed,
            )
            fit_runtime_seconds += perf_counter() - forecast_runtime_started
            forecast = _extract_dashboard_forecast(
                forecast_fit,
                future_times - time_seconds[observation_count - 1],
                experiment.prediction_sample_count,
            )
        detection_id, nis, measurement_covariance = steps[observation_count - 1]
        update = PosteriorDashboardUpdate(
            observation_count=observation_count,
            fit_runtime_seconds=fit_runtime_seconds,
            samples_by_parameter=_extract_dashboard_samples(fit, specs),
            effective_sample_size=(
                tracker.filter.effective_sample_size if method == "smc" else None
            ),
            particle_count=smc_config.particle_count if method == "smc" else None,
            resample_count=tracker.filter.resample_count if method == "smc" else None,
            predictive_log_density=(
                getattr(tracker.filter, "last_log_predictive_density", None)
                if detection_id is not None
                else None
            ),
            is_prior_predictive=tracker.is_prior_predictive,
            forecast=forecast,
            tracked_positions=np.asarray(tracked_positions),
            radar_tracking_active=True,
            associated_input=associated_input,
            radar_detection_id=detection_id,
            radar_nis=nis,
            radar_measurement_covariance=measurement_covariance,
            radar_cycle_counter=selected_cycles[observation_count - 1].cycle_counter,
        )
        cached_updates[observation_count] = update
        return update

    return trajectory, maximum_observation_count, 1, load_radar_update


def _prepare_posterior_dashboard_trajectory(
    trajectory_data,
    *,
    experiment,
    reserve_prediction,
):
    start_index = experiment.start_index
    if (
        isinstance(start_index, bool)
        or not isinstance(start_index, int)
        or start_index < 0
    ):
        raise ValueError("start_index must be a non-negative integer.")
    selected_trajectory_data = trajectory_data.iloc[start_index:]
    if len(selected_trajectory_data) < bayesian_model.MIN_OBSERVATION_COUNT + 1:
        raise ValueError(
            f"Start index {start_index} is too large: the selected trajectory has "
            f"{len(trajectory_data)} positions, but at least four consecutive "
            "positions are required."
        )
    selected_trajectory_data = _select_trajectory_rows_at_interval(
        selected_trajectory_data,
        experiment.observation_interval_seconds,
    )
    available_observation_count = len(selected_trajectory_data)
    if available_observation_count < bayesian_model.MIN_OBSERVATION_COUNT + 1:
        if experiment.observation_interval_seconds is None:
            prefix = "The selected trajectory"
        else:
            prefix = (
                f"Observation interval {experiment.observation_interval_seconds:g} s"
            )
        raise ValueError(
            f"{prefix} leaves only {available_observation_count} positions; at least "
            "four consecutive positions are required."
        )
    maximum_supported_count = available_observation_count - int(reserve_prediction)
    maximum_observation_count = experiment.maximum_observation_count
    if maximum_observation_count is None:
        maximum_observation_count = maximum_supported_count
    if (
        isinstance(maximum_observation_count, bool)
        or not isinstance(maximum_observation_count, int)
        or not bayesian_model.MIN_OBSERVATION_COUNT
        <= maximum_observation_count
        <= maximum_supported_count
    ):
        raise ValueError(
            "maximum_observation_count must fit within the selected trajectory."
        )

    complete_window = observation_window.prepare_processed_trajectory_window(
        selected_trajectory_data,
        observation_count=available_observation_count - 1,
        prediction_count=1,
        start_index=0,
    )
    time_seconds = np.asarray(complete_window.time_seconds, dtype=float)
    observed_x = np.asarray(complete_window.x_meters, dtype=float).copy()
    observed_y = np.asarray(complete_window.y_meters, dtype=float).copy()
    supplied_reference_columns = set(REFERENCE_POSITION_COLUMNS).intersection(
        selected_trajectory_data.columns
    )
    if supplied_reference_columns:
        if supplied_reference_columns != set(REFERENCE_POSITION_COLUMNS):
            raise ValueError(
                "Reference positions require both ground_truth_x and ground_truth_y."
            )
        reference_x, reference_y = (
            pd.to_numeric(selected_trajectory_data[name], errors="raise").to_numpy(
                dtype=float
            )
            for name in REFERENCE_POSITION_COLUMNS
        )
        if not np.all(np.isfinite(reference_x)) or not np.all(np.isfinite(reference_y)):
            raise ValueError("Reference ground_truth_x/y must contain finite values.")
    else:
        reference_x = observed_x.copy()
        reference_y = observed_y.copy()
    (
        reference_heading_degrees,
        reference_turn_rate_degrees_per_second,
        reference_turn_rate_is_derived,
        reference_turn_rate_minimum_observation_count,
    ) = _reference_heading_and_turn_rate(
        selected_trajectory_data,
        start_index=0,
        count=available_observation_count,
        time_seconds=time_seconds,
        reference_x=reference_x,
        reference_y=reference_y,
    )
    selected_reference = selected_trajectory_data.iloc[:available_observation_count]
    native_speed = _reference_motion_column(selected_reference, "speed")
    native_heading = _reference_motion_column(selected_reference, "heading")
    position_noise_std_m = numeric_validation.validate_non_negative_finite(
        "position_noise_std_m",
        experiment.position_noise_std_m,
    )
    position_noise_seed = numeric_validation.validate_non_negative_integer(
        "position_noise_seed",
        experiment.position_noise_seed,
    )
    if position_noise_std_m > 0.0:
        noise_generator = np.random.default_rng(position_noise_seed)
        observed_x += noise_generator.normal(
            0.0,
            position_noise_std_m,
            available_observation_count,
        )
        observed_y += noise_generator.normal(
            0.0,
            position_noise_std_m,
            available_observation_count,
        )
    trajectory = PosteriorDashboardTrajectory(
        reference_x,
        reference_y,
        observed_x,
        observed_y,
        reference_speed_mps=native_speed
        if native_speed is not None
        else _reference_speed_from_positions(
            time_seconds,
            reference_x,
            reference_y,
        ),
        reference_heading_degrees=reference_heading_degrees,
        reference_turn_rate_degrees_per_second=reference_turn_rate_degrees_per_second,
        reference_turn_rate_is_derived=reference_turn_rate_is_derived,
        reference_turn_rate_minimum_observation_count=reference_turn_rate_minimum_observation_count,
        reference_speed_is_derived=native_speed is None,
        reference_heading_is_derived=native_heading is None,
        reference_speed_minimum_observation_count=2 if native_speed is None else 1,
        reference_heading_minimum_observation_count=2 if native_heading is None else 1,
        reference_time_seconds=time_seconds,
        reference_longitude=complete_window.reference_longitude,
        reference_latitude=complete_window.reference_latitude,
    )
    return trajectory, time_seconds, maximum_observation_count


def _select_trajectory_rows_at_interval(trajectory_data, interval_seconds):
    """Optionally keep positions at least one interval apart in time."""
    if trajectory_data.empty:
        return trajectory_data.copy()
    timestamps = pd.to_numeric(trajectory_data["time"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Trajectory times must be finite seconds.")
    if interval_seconds is None:
        return trajectory_data.copy()
    interval_seconds = numeric_validation.validate_positive_finite(
        "observation_interval_seconds",
        interval_seconds,
    )
    selected_indices = [0]
    last_timestamp = timestamps[0]
    for index, timestamp in enumerate(timestamps[1:], start=1):
        if timestamp - last_timestamp >= interval_seconds:
            selected_indices.append(index)
            last_timestamp = timestamp
    return trajectory_data.iloc[selected_indices].copy()


def _validate_update_observation_count(observation_count, *, minimum, maximum):
    if (
        isinstance(observation_count, bool)
        or not isinstance(observation_count, int)
        or not minimum <= observation_count <= maximum
    ):
        raise ValueError(f"observation_count must be between {minimum} and {maximum}.")


def _extract_dashboard_forecast(fit, time_offsets_seconds, sample_count):
    """Summarize all latent draws, keeping only a bounded selection of full paths."""
    x = reporting.posterior_variable_samples(fit, "x_prediction")
    y = reporting.posterior_variable_samples(fit, "y_prediction")
    if (
        x.ndim != 2
        or x.shape != y.shape
        or x.shape[0] < 2
        or x.shape[1] != len(time_offsets_seconds)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        raise ValueError("Forecast draws must be finite matching (draw, time) arrays.")
    positions = np.stack((x, y), axis=-1)
    indices = np.linspace(
        0, len(positions) - 1, min(sample_count, len(positions)), dtype=int
    )
    origins = _extract_forecast_origins(fit, len(positions))
    try:
        noise = reporting.posterior_variable_samples(fit, "sigma_position_observation")
    except (KeyError, ValueError):
        # Older custom adapters may provide future positions without noise draws.
        noise = None
    return PosteriorDashboardForecast(
        time_offsets_seconds=time_offsets_seconds,
        median_positions=np.median(positions, axis=0),
        sample_positions=positions[indices],
        posterior_positions=positions,
        sample_origin_positions=None if origins is None else origins[indices],
        position_observation_noise_samples=noise,
    )


def _extract_forecast_origins(fit, draw_count):
    """Read paired online origins or the final latent state of batch draws."""
    try:
        x = reporting.posterior_variable_samples(fit, "x_at_origin")
        y = reporting.posterior_variable_samples(fit, "y_at_origin")
    except (KeyError, ValueError):
        try:
            x = reporting.posterior_variable_samples(fit, "x_state")[:, -1]
            y = reporting.posterior_variable_samples(fit, "y_state")[:, -1]
        except (KeyError, ValueError):
            # Older custom forecast adapters can provide future positions only.
            return None
    origins = np.column_stack((x, y))
    if origins.shape != (draw_count, 2) or not np.all(np.isfinite(origins)):
        raise ValueError(
            "Forecast origins must be finite matching (draw, xy) positions."
        )
    return origins


def _extract_dashboard_samples(fit, specs):
    return {
        spec.parameter_name: prior_posterior.extract_posterior_samples(fit, spec)
        for spec in specs
    }


def _reference_heading_and_turn_rate(
    trajectory_data, *, start_index, count, time_seconds, reference_x, reference_y
):
    """Use simulation truth columns when present, otherwise raw-route derivatives."""
    ordered_data = (
        trajectory_data.sort_values("time")
        .reset_index(drop=True)
        .iloc[start_index : start_index + count]
    )
    heading = _reference_motion_column(ordered_data, "heading")
    native_heading = heading is not None
    if heading is None:
        _, heading = calculate_motion_from_positions(
            reference_x, reference_y, time_seconds
        )
    turn_rate = _reference_motion_column(ordered_data, "turn_rate")
    if turn_rate is not None:
        return np.rad2deg(heading), np.rad2deg(turn_rate), False, 1
    turn_rate = calculate_signed_turn_rate_from_yaw(heading, time_seconds)
    return np.rad2deg(heading), np.rad2deg(turn_rate), True, 2 if native_heading else 3


def _reference_speed_from_positions(time_seconds, x_meters, y_meters):
    """Derive display-only speeds from successive local positions."""
    speed, _ = calculate_motion_from_positions(x_meters, y_meters, time_seconds)
    return speed


def _reference_motion_column(data, quantity):
    """Return an authoritative native column, without replacing invalid values."""
    for name in REFERENCE_MOTION_COLUMNS[quantity]:
        if name in data.columns:
            values = pd.to_numeric(data[name], errors="raise").to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Reference column {name} must contain finite values.")
            return values
    return None


def read_dashboard_trajectory(csv_path):
    """Keep optional reference labels separately from the shared x/y inputs."""
    return observations_io.read_position_trajectory(csv_path)


def create_smc_posterior_dashboard_loader(
    trajectory_data,
    *,
    start_index,
    position_noise_std_m,
    position_noise_seed,
    priors,
    smc_config,
    smc_seed,
    initialize_filter=None,
):
    """Create one SMC stream that exposes all dashboard parameters per stage."""
    experiment = PosteriorDashboardConfig(
        start_index=start_index,
        maximum_observation_count=None,
        position_noise_std_m=position_noise_std_m,
        position_noise_seed=position_noise_seed,
        inference_method="smc",
        inference_seed=smc_seed,
        prediction_count=0,  # Preserve this legacy posterior-only convenience API.
    )
    trajectory, maximum_observation_count, _, load_update = (
        create_posterior_dashboard_loader(
            trajectory_data,
            experiment=experiment,
            priors=priors,
            vi_config={},
            mcmc_config={},
            smc_config=smc_config,
            initialize_online_filter=initialize_filter,
        )
    )
    return trajectory, maximum_observation_count, load_update


def run_bayesian_ctrv_posterior_dashboard(
    *,
    data_file,
    experiment,
    priors,
    vi_config,
    mcmc_config,
    smc_config,
    playback_interval_ms,
    show_legend,
    coordinate_display_mode="m",
    show=True,
):
    """Run the interactive trajectory and posterior dashboard."""
    if not isinstance(experiment, PosteriorDashboardConfig):
        raise TypeError("experiment must be a PosteriorDashboardConfig instance.")
    trajectory_data = (
        observations_io.read_position_trajectory(data_file)
        .sort_values("time")
        .reset_index(drop=True)
    )
    if trajectory_data.empty:
        raise ValueError("The selected CSV file contains no trajectory rows.")

    (
        trajectory,
        maximum_observation_count,
        minimum_posterior_observation_count,
        load_update,
    ) = create_posterior_dashboard_loader(
        trajectory_data,
        experiment=experiment,
        priors=priors,
        vi_config=vi_config,
        mcmc_config=mcmc_config,
        smc_config=smc_config,
    )
    figure, navigator = create_sequential_posterior_dashboard_figure(
        trajectory,
        priors,
        load_update,
        maximum_observation_count=maximum_observation_count,
        minimum_posterior_observation_count=(minimum_posterior_observation_count),
        show_legend=show_legend,
        playback_interval_ms=playback_interval_ms,
        prediction_count=experiment.prediction_count,
        coordinate_display_mode=coordinate_display_mode,
    )
    if show:
        plt.show(block=True)
    plt.close(figure)
    return figure, navigator
