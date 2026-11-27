"""Validated display options, independent of Tk and model fitting."""

from dataclasses import dataclass
from math import isfinite

from bayestraj.validation.metrics import STUDENT_T_DEGREES_OF_FREEDOM

METRICS = {
    "ade_m": "ADE",
    "fde_m": "FDE",
    "rmse_m": "RMSE",
    "energy_score_m": "Energy Score",
    "mean_negative_log_predictive_density": "NLPD (Gaussian)",
    "mean_student_t_negative_log_predictive_density": f"NLPD (Student-t, ν={STUDENT_T_DEGREES_OF_FREEDOM})",
    "fit_runtime_seconds": "Runtime",
}


@dataclass(frozen=True)
class ViewerOptions:
    top_metric: str = "ade_m"
    bottom_metric: str = "mean_negative_log_predictive_density"
    follow_metric_time: bool = False
    metric_window_width: float = 60.0
    metric_y_scale: str = "linear"
    coordinate_display_mode: str = "m"
    follow_ship: bool = True
    ship_view_span: float = 100.0
    show_trajectory_legend: bool = True
    show_metric_legend: bool = True
    language: str = "en"
    single_metric_layout: bool = True
    show_reference_trajectory: bool = True
    show_reference_points: bool = False
    show_observed_trajectory: bool = True
    show_current_position: bool = True
    show_reference_forecast_segment: bool = False
    playback_interval_seconds: float = 0.2

    def __post_init__(self):
        if self.top_metric not in METRICS or self.bottom_metric not in METRICS:
            raise ValueError("Select a supported metric for each diagram.")
        if self.language not in {"en", "de"}:
            raise ValueError("Select English or German.")
        if self.metric_y_scale not in ("linear", "symlog"):
            raise ValueError("metric_y_scale must be 'linear' or 'symlog'.")
        if self.coordinate_display_mode not in ("m", "km"):
            raise ValueError("coordinate_display_mode must be 'm' or 'km'.")
        for name in ("metric_window_width", "ship_view_span"):
            value = float(getattr(self, name))
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero.")
            object.__setattr__(self, name, value)
        message = "Playback interval must be finite and at least 0.001 s."
        try:
            interval = float(self.playback_interval_seconds)
        except (TypeError, ValueError) as error:
            raise ValueError(message) from error
        if not isfinite(interval) or interval < 0.001:
            raise ValueError(message)
        object.__setattr__(self, "playback_interval_seconds", interval)

    @property
    def playback_interval_ms(self):
        return round(self.playback_interval_seconds * 1000)
