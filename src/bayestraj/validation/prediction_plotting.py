"""Plot posterior-predictive trajectories for Bayesian evaluation."""

import warnings
from numbers import Integral, Real

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.stats import gaussian_kde

import bayestraj.observations.coordinates as coordinates
import bayestraj.validation.metrics as metrics
import bayestraj.validation.reporting as reporting

DEFAULT_SAMPLE_TRAJECTORIES = 15
PREDICTION_REGION_LEVELS = (0.5, 0.9)
SUPPORTED_PREDICTION_REGION_LEVELS = (*PREDICTION_REGION_LEVELS, 0.99)
PLOT_COORDINATE_MODES = ("m", "km", "gps")
# Plot typography
PLOT_TITLE_PAD = 16
PLOT_TITLE_FONT_SIZE = 13
PLOT_TITLE_FONT_WEIGHT = "bold"
AXIS_LABEL_FONT_SIZE = 13
AXIS_TICK_FONT_SIZE = 11

# Plot layout
PLOT_FIGURE_SIZE = (9, 7)
PLOT_MAX_WIDTH_TO_HEIGHT_RATIO = 2.0
PLOT_UPPER_PADDING_FRACTION = 0.85
GRID_ALPHA = 0.2
LEGEND_LOCATION = "upper right"
LEGEND_FRAME_ALPHA = 0.9

# Plot footer
FOOTER_BOTTOM = 0.02
FOOTER_LAYOUT_BOTTOM = 0.14
FOOTER_FONT_SIZE = 9
FOOTER_FACE_COLOR = "white"
FOOTER_EDGE_COLOR = "0.75"
FOOTER_ALPHA = 0.82

# Trajectory appearance
OBSERVED_TRAJECTORY_COLOR = "tab:blue"
OBSERVED_TRAJECTORY_LINE_WIDTH = 2.0
REFERENCE_TRAJECTORY_COLOR = "black"
REFERENCE_TRAJECTORY_LINE_STYLE = "--"
REFERENCE_TRAJECTORY_LINE_WIDTH = 2.0
PREDICTION_ORIGIN_COLOR = OBSERVED_TRAJECTORY_COLOR
PREDICTION_ORIGIN_EDGE_COLOR = "white"
PREDICTION_ORIGIN_EDGE_LINE_WIDTH = 0.6
POSITION_MARKER = "o"
POSITION_MARKER_SIZE = 5.5
POSITION_MARKER_EDGE_LINE_WIDTH = 1.0
EMPHASIZED_PREDICTION_ORIGIN_SIZE = 72.0
EMPHASIZED_PREDICTION_ORIGIN_EDGE_COLOR = "black"

# Posterior appearance
POSTERIOR_COLOR = "tab:red"
PREDICTION_STEP_COLORS = (
    "#7C3AED",  # Purple
    "#059669",  # Green
    "#2563EB",  # Blue
    "#D97706",  # Amber
    "#DB2777",  # Pink
    "#0891B2",  # Cyan
)
PREDICTION_REGION_LINE_STYLES = {0.5: "solid", 0.9: "dashed", 0.99: "dotted"}
POSTERIOR_SAMPLE_ALPHA = 0.12
POSTERIOR_SAMPLE_LINE_WIDTH = 0.8
POSTERIOR_MEDIAN_ALPHA = 1.0
POSTERIOR_MEDIAN_LINE_WIDTH = 2.0
PREDICTION_REGION_50_ALPHA = 0.22
PREDICTION_REGION_90_ALPHA = 0.10
PREDICTION_REGION_99_ALPHA = 0.05
PREDICTION_REGION_EDGE_LINE_WIDTH = 0.7
PREDICTION_DENSITY_GRID_SIZE = 80
PREDICTION_DENSITY_CONTOUR_LINE_WIDTH = 1.2


def plot_trajectory_paths(
    observed_path,
    reference_path,
    forecast_paths,
    *,
    title,
    observed_label="Beobachtungen",
    context_path=None,
    context_label="Frühere Beobachtungen (nicht für Fit)",
    reference_label="Referenztrajektorie",
    forecast_label="Posterior-prädiktiver Mittelwert",
    sample_paths=(),
    sample_label="Posterior-prädiktive Trajektorien",
    prediction_origins=None,
    prediction_origin_label="Beobachtungsende / Prognosebeginn",
    posterior_draws=None,
    forecast_time_seconds=None,
    posterior_draw_groups=(),
    forecast_time_groups=(),
    annotate_prediction_regions=True,
    annotation_text=None,
    figsize=PLOT_FIGURE_SIZE,
    forecast_alpha=POSTERIOR_MEDIAN_ALPHA,
    forecast_linewidth=POSTERIOR_MEDIAN_LINE_WIDTH,
    forecast_horizon_seconds=None,
    forecast_horizon_groups=(),
    show_position_markers=False,
    x_axis_label="Ostposition x [m]",
    y_axis_label="Nordposition y [m]",
    spatial_aspect=1.0,
):
    """Draw observed, reference, sampled, and central forecast paths."""
    if title is not None:
        title = _non_empty_text("title", title)
    observed_label = _non_empty_text("observed_label", observed_label)
    forecast_label = _non_empty_text("forecast_label", forecast_label)
    x_axis_label = _non_empty_text("x_axis_label", x_axis_label)
    y_axis_label = _non_empty_text("y_axis_label", y_axis_label)
    spatial_aspect = _positive_finite_number("spatial_aspect", spatial_aspect)
    observed_x, observed_y = _path_arrays("observed_path", observed_path)
    context = None
    if context_path is not None:
        context = _path_arrays("context_path", context_path)
        context_label = _non_empty_text("context_label", context_label)
    reference = None
    if reference_path is not None:
        reference = _path_arrays("reference_path", reference_path)
        reference_label = _non_empty_text("reference_label", reference_label)
    forecasts = _path_collection(
        "forecast_paths",
        forecast_paths,
        require_non_empty=True,
    )
    samples = _path_collection("sample_paths", sample_paths)
    if samples:
        sample_label = _non_empty_text("sample_label", sample_label)
    if prediction_origins is not None:
        origin_x, origin_y = _path_arrays(
            "prediction_origins",
            prediction_origins,
        )
        prediction_origin_label = _non_empty_text(
            "prediction_origin_label",
            prediction_origin_label,
        )

    figure, axis = plt.subplots(figsize=figsize)
    context_line = None
    if context is not None:
        context_line = axis.plot(
            *context,
            color=OBSERVED_TRAJECTORY_COLOR,
            alpha=0.35,
            linestyle="--",
            linewidth=OBSERVED_TRAJECTORY_LINE_WIDTH,
            label=context_label,
        )[0]
    observed_marker_style = (
        {
            "marker": POSITION_MARKER,
            "markersize": POSITION_MARKER_SIZE,
            "markeredgewidth": 0.0,
        }
        if show_position_markers
        else {}
    )
    observed_line = axis.plot(
        observed_x,
        observed_y,
        color=OBSERVED_TRAJECTORY_COLOR,
        linewidth=OBSERVED_TRAJECTORY_LINE_WIDTH,
        label=observed_label,
        **observed_marker_style,
    )[0]
    reference_line = None
    if reference is not None:
        reference_line = axis.plot(
            *reference,
            color=REFERENCE_TRAJECTORY_COLOR,
            linestyle=REFERENCE_TRAJECTORY_LINE_STYLE,
            linewidth=REFERENCE_TRAJECTORY_LINE_WIDTH,
            label=reference_label,
            marker=POSITION_MARKER if show_position_markers else None,
            markersize=POSITION_MARKER_SIZE,
            markerfacecolor="none",
            markeredgewidth=POSITION_MARKER_EDGE_LINE_WIDTH,
        )[0]

    region_inputs = _prediction_region_inputs(
        posterior_draws,
        forecast_time_seconds,
        posterior_draw_groups,
        forecast_time_groups,
    )
    region_handles = []
    for group_index, (group_draws, group_times) in enumerate(region_inputs):
        handles = _draw_prediction_regions(
            axis,
            group_draws,
            group_times,
            annotate_time=annotate_prediction_regions,
            group_index=group_index if len(region_inputs) > 1 else None,
        )
        if not region_handles:
            region_handles = handles

    sample_lines = []
    for sample_index, (x_values, y_values) in enumerate(samples):
        sample_lines.append(
            axis.plot(
                x_values,
                y_values,
                color=POSTERIOR_COLOR,
                alpha=POSTERIOR_SAMPLE_ALPHA,
                linewidth=POSTERIOR_SAMPLE_LINE_WIDTH,
                label=(
                    f"{sample_label} (n = {len(samples)})"
                    if sample_index == 0
                    else None
                ),
                zorder=2,
            )[0]
        )

    forecast_lines = []
    for path_index, (x_values, y_values) in enumerate(forecasts):
        forecast_lines.append(
            axis.plot(
                x_values,
                y_values,
                color=POSTERIOR_COLOR,
                alpha=forecast_alpha,
                linewidth=forecast_linewidth,
                label=forecast_label if path_index == 0 else None,
                zorder=4,
                marker=POSITION_MARKER if show_position_markers else None,
                markersize=POSITION_MARKER_SIZE,
                markeredgewidth=0.0,
            )[0]
        )
    horizon_groups = tuple(forecast_horizon_groups)
    if forecast_horizon_seconds is not None and horizon_groups:
        raise ValueError(
            "forecast_horizon_seconds cannot be combined with forecast_horizon_groups."
        )
    if forecast_horizon_seconds is not None:
        if len(forecasts) != 1:
            raise ValueError(
                "forecast_horizon_seconds requires exactly one forecast path."
            )
        _label_forecast_path(
            axis,
            forecasts[0],
            forecast_horizon_seconds,
        )
    elif horizon_groups:
        if len(horizon_groups) != len(forecasts):
            raise ValueError(
                "forecast_horizon_groups must contain one time vector per "
                "forecast path."
            )
        for forecast_path, horizon_seconds in zip(
            forecasts,
            horizon_groups,
            strict=True,
        ):
            _label_forecast_path(axis, forecast_path, horizon_seconds)

    origin_artist = None
    if prediction_origins is not None:
        origin_artist = axis.scatter(
            origin_x,
            origin_y,
            color=PREDICTION_ORIGIN_COLOR,
            edgecolor=(
                EMPHASIZED_PREDICTION_ORIGIN_EDGE_COLOR
                if show_position_markers
                else PREDICTION_ORIGIN_EDGE_COLOR
            ),
            linewidth=(
                POSITION_MARKER_EDGE_LINE_WIDTH
                if show_position_markers
                else PREDICTION_ORIGIN_EDGE_LINE_WIDTH
            ),
            s=EMPHASIZED_PREDICTION_ORIGIN_SIZE if show_position_markers else None,
            zorder=5,
            label=prediction_origin_label,
        )

    legend_handles = []
    if context_line is not None:
        legend_handles.append(context_line)
    legend_handles.append(observed_line)
    if reference_line is not None:
        legend_handles.append(reference_line)
    if sample_lines:
        legend_handles.append(sample_lines[0])
    legend_handles.extend(region_handles)
    legend_handles.append(forecast_lines[0])
    if origin_artist is not None:
        legend_handles.append(origin_artist)

    if title is not None:
        axis.set_title(
            title,
            pad=PLOT_TITLE_PAD,
            fontsize=PLOT_TITLE_FONT_SIZE,
            fontweight=PLOT_TITLE_FONT_WEIGHT,
        )
    axis.set_xlabel(x_axis_label, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel(y_axis_label, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.tick_params(axis="both", labelsize=AXIS_TICK_FONT_SIZE)
    _reserve_vertical_layout_space(axis, spatial_aspect=spatial_aspect)
    axis.set_aspect(spatial_aspect, adjustable="box")
    axis.grid(alpha=GRID_ALPHA)
    axis.legend(
        handles=legend_handles,
        loc=LEGEND_LOCATION,
        framealpha=LEGEND_FRAME_ALPHA,
    )
    if annotation_text is not None:
        annotation_text = _non_empty_text("annotation_text", annotation_text)
        figure.text(
            0.5,
            FOOTER_BOTTOM,
            annotation_text,
            horizontalalignment="center",
            verticalalignment="bottom",
            fontsize=FOOTER_FONT_SIZE,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": FOOTER_FACE_COLOR,
                "edgecolor": FOOTER_EDGE_COLOR,
                "alpha": FOOTER_ALPHA,
            },
        )
        figure.tight_layout(rect=(0, FOOTER_LAYOUT_BOTTOM, 1, 1))
    else:
        figure.tight_layout()
    return figure, axis


def _reserve_vertical_layout_space(axis, *, spatial_aspect):
    """Make a wide trajectory plot taller while preserving spatial scale."""
    x_min, x_max = axis.get_xlim()
    y_min, y_max = axis.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    minimum_y_span = x_span / (PLOT_MAX_WIDTH_TO_HEIGHT_RATIO * spatial_aspect)
    if y_span >= minimum_y_span:
        return

    additional_y_span = minimum_y_span - y_span
    axis.set_ylim(
        y_min - (1 - PLOT_UPPER_PADDING_FRACTION) * additional_y_span,
        y_max + PLOT_UPPER_PADDING_FRACTION * additional_y_span,
    )


def plot_prediction(
    window,
    fit,
    *,
    plot_mode="evaluation",
    show_sample_trajectories=True,
    max_sample_trajectories=DEFAULT_SAMPLE_TRAJECTORIES,
    sample_seed=42,
    state_prediction_variable_names=("x_prediction_mean", "y_prediction_mean"),
    observed_position_values=None,
    observed_trajectory_label="Beobachtungen",
    position_noise_std_m=None,
    coordinate_mode="m",
    title=None,
    forecast_label="Posterior-prädiktiver Mittelwert",
    sample_label="Posterior-prädiktive Trajektorien",
    show_time_labels=True,
):
    """Plot an evaluation or operational posterior-predictive trajectory."""
    plot_mode = _validate_plot_mode(plot_mode)
    coordinate_mode = normalize_plot_coordinate_mode(coordinate_mode)
    plot_data = _prepare_prediction_plot_data(
        window,
        fit,
        show_sample_trajectories=show_sample_trajectories,
        max_sample_trajectories=max_sample_trajectories,
        sample_seed=sample_seed,
        state_prediction_variable_names=state_prediction_variable_names,
        observed_position_values=observed_position_values,
        observed_trajectory_label=observed_trajectory_label,
        coordinate_mode=coordinate_mode,
    )
    reference_path = None
    if plot_mode == "evaluation":
        held_out_x_meters = np.concatenate(
            (
                [plot_data["prediction_start_meters"][0]],
                window.x_meters[window.prediction_slice],
            )
        )
        held_out_y_meters = np.concatenate(
            (
                [plot_data["prediction_start_meters"][1]],
                window.y_meters[window.prediction_slice],
            )
        )
        reference_path = _convert_plot_coordinates(
            window,
            held_out_x_meters,
            held_out_y_meters,
            coordinate_mode=coordinate_mode,
        )
    figure, axis = plot_trajectory_paths(
        observed_path=plot_data["observed_path"],
        context_path=plot_data["context_path"],
        reference_path=reference_path,
        forecast_paths=(plot_data["mean_path"],),
        sample_paths=plot_data["sample_paths"],
        prediction_origins=plot_data["prediction_origin"],
        posterior_draws=plot_data["posterior_draws"],
        forecast_time_seconds=plot_data["forecast_time_seconds"],
        annotate_prediction_regions=show_time_labels,
        title=title,
        observed_label=plot_data["observed_label"],
        forecast_label=forecast_label,
        sample_label=sample_label,
        show_position_markers=True,
        x_axis_label=plot_data["x_axis_label"],
        y_axis_label=plot_data["y_axis_label"],
        spatial_aspect=plot_data["spatial_aspect"],
    )
    if coordinate_mode == "gps":
        axis.ticklabel_format(style="plain", useOffset=False)
    plt.show()
    return figure, axis


def plot_operational_prediction(
    window,
    fit,
    *,
    show_sample_trajectories=True,
    max_sample_trajectories=DEFAULT_SAMPLE_TRAJECTORIES,
    sample_seed=42,
    state_prediction_variable_names=("x_prediction_mean", "y_prediction_mean"),
    observed_position_values=None,
    observed_trajectory_label="Beobachtungen",
    position_noise_std_m=None,
    coordinate_mode="m",
    title=None,
    forecast_label="Posterior-prädiktiver Mittelwert",
    sample_label="Posterior-prädiktive Trajektorien",
    show_time_labels=True,
):
    """Plot an operational forecast through the shared plot-mode interface."""
    return plot_prediction(
        window,
        fit,
        plot_mode="operational",
        show_sample_trajectories=show_sample_trajectories,
        max_sample_trajectories=max_sample_trajectories,
        sample_seed=sample_seed,
        state_prediction_variable_names=state_prediction_variable_names,
        observed_position_values=observed_position_values,
        observed_trajectory_label=observed_trajectory_label,
        position_noise_std_m=position_noise_std_m,
        coordinate_mode=coordinate_mode,
        title=title,
        forecast_label=forecast_label,
        sample_label=sample_label,
        show_time_labels=show_time_labels,
    )


def _prepare_prediction_plot_data(
    window,
    fit,
    *,
    show_sample_trajectories,
    max_sample_trajectories,
    sample_seed,
    state_prediction_variable_names,
    observed_position_values,
    observed_trajectory_label,
    coordinate_mode,
):
    """Build plot-ready paths from existing posterior draws."""
    observed_label = _non_empty_text(
        "observed_trajectory_label",
        observed_trajectory_label,
    )
    variable_names = _prediction_variable_names(state_prediction_variable_names)
    observed_x, observed_y = _resolve_observed_position_values(
        window,
        observed_position_values,
    )
    x_samples = reporting.posterior_variable_samples(fit, variable_names[0])
    y_samples = reporting.posterior_variable_samples(fit, variable_names[1])
    _validate_prediction_samples(window, x_samples, y_samples)
    if not isinstance(show_sample_trajectories, bool):
        raise ValueError("show_sample_trajectories must be a boolean.")

    prediction_start_x = observed_x[-1]
    prediction_start_y = observed_y[-1]
    connected_x_samples = np.column_stack(
        (np.full(len(x_samples), prediction_start_x), x_samples)
    )
    connected_y_samples = np.column_stack(
        (np.full(len(y_samples), prediction_start_y), y_samples)
    )
    observed_x, observed_y = _convert_plot_coordinates(
        window,
        observed_x,
        observed_y,
        coordinate_mode=coordinate_mode,
    )
    connected_x_samples, connected_y_samples = _convert_plot_coordinates(
        window,
        connected_x_samples,
        connected_y_samples,
        coordinate_mode=coordinate_mode,
    )
    x_samples = connected_x_samples[:, 1:]
    y_samples = connected_y_samples[:, 1:]
    sample_indices = (
        _sample_trajectory_indices(
            len(x_samples),
            max_sample_trajectories,
            sample_seed,
        )
        if show_sample_trajectories
        else np.asarray([], dtype=int)
    )
    sample_paths = tuple(
        (connected_x_samples[index], connected_y_samples[index])
        for index in sample_indices
    )
    prediction_start_time = float(window.time_seconds[window.observation_count - 1])
    prediction_times = np.asarray(
        window.time_seconds[window.prediction_slice],
        dtype=float,
    )
    x_axis_label, y_axis_label, spatial_aspect = _coordinate_plot_spec(
        window,
        coordinate_mode,
    )

    return {
        "variable_names": variable_names,
        "observed_label": observed_label,
        "observed_path": (observed_x, observed_y),
        "context_path": None,
        "prediction_start_meters": (prediction_start_x, prediction_start_y),
        "prediction_origin": (
            np.asarray([connected_x_samples[0, 0]]),
            np.asarray([connected_y_samples[0, 0]]),
        ),
        "posterior_draws": (x_samples, y_samples),
        "sample_paths": sample_paths,
        "mean_path": (
            np.mean(connected_x_samples, axis=0),
            np.mean(connected_y_samples, axis=0),
        ),
        "forecast_time_seconds": np.concatenate(
            ([0.0], prediction_times - prediction_start_time)
        ),
        "x_axis_label": x_axis_label,
        "y_axis_label": y_axis_label,
        "spatial_aspect": spatial_aspect,
    }


def _prediction_region_inputs(
    posterior_draws,
    forecast_time_seconds,
    posterior_draw_groups,
    forecast_time_groups,
):
    """Return aligned single- or multiple-forecast uncertainty inputs."""
    draw_groups = tuple(posterior_draw_groups)
    time_groups = tuple(forecast_time_groups)
    if posterior_draws is not None:
        if draw_groups or time_groups:
            raise ValueError(
                "posterior_draws cannot be combined with posterior_draw_groups."
            )
        return ((posterior_draws, forecast_time_seconds),)
    if len(draw_groups) != len(time_groups):
        raise ValueError(
            "posterior_draw_groups and forecast_time_groups must have equal length."
        )
    return tuple(zip(draw_groups, time_groups, strict=True))


def _draw_prediction_regions(
    axis,
    posterior_draws,
    forecast_time_seconds,
    *,
    annotate_time=True,
    group_index=None,
    region_probabilities=PREDICTION_REGION_LEVELS,
):
    """Draw the Gaussian moment ellipses used for scored coverage."""
    x_samples, y_samples = _posterior_draw_arrays(posterior_draws)
    horizon_seconds = _prediction_horizon_seconds(
        forecast_time_seconds,
        x_samples.shape[1],
    )
    region_styles = {
        0.99: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_99_ALPHA,
            "Covariance ellipse (99 %)",
        ),
        0.9: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_90_ALPHA,
            "Covariance ellipse (90 %)",
        ),
        0.5: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_50_ALPHA,
            "Covariance ellipse (50 %)",
        ),
    }
    selected_probabilities = tuple(region_probabilities)
    if any(probability not in region_styles for probability in selected_probabilities):
        raise ValueError("region_probabilities must contain supported regions.")
    if not selected_probabilities:
        return []
    centers = []
    for time_index in range(x_samples.shape[1]):
        regions = metrics.gaussian_covariance_regions(
            x_samples[:, time_index],
            y_samples[:, time_index],
            probabilities=selected_probabilities,
        )
        center = next(iter(regions.values())).center
        centers.append(center)
        for probability in reversed(SUPPORTED_PREDICTION_REGION_LEVELS):
            if probability not in regions:
                continue
            color, alpha, _ = region_styles[probability]
            region = regions[probability]
            ellipse = Ellipse(
                xy=center,
                width=region.width,
                height=region.height,
                angle=region.angle_degrees,
                facecolor=color,
                edgecolor=color,
                linewidth=PREDICTION_REGION_EDGE_LINE_WIDTH,
                alpha=alpha,
                zorder=1,
            )
            group_suffix = "" if group_index is None else f"-g{group_index}"
            ellipse.set_gid(
                "posterior-predictive-region-"
                f"{probability:g}{group_suffix}-t{time_index}"
            )
            axis.add_patch(ellipse)

    if annotate_time:
        _label_prediction_horizons(axis, centers, horizon_seconds)
    return [
        Patch(
            facecolor=region_styles[probability][0],
            edgecolor="none",
            alpha=region_styles[probability][1],
            label=region_styles[probability][2],
        )
        for probability in SUPPORTED_PREDICTION_REGION_LEVELS
        if probability in selected_probabilities
    ]


def _draw_prediction_density_contours(
    axis,
    posterior_draws,
    forecast_time_seconds,
    *,
    annotate_time=True,
    group_index=None,
    region_probabilities=PREDICTION_REGION_LEVELS,
):
    """Draw highest-density posterior contours for every future time point."""
    x_samples, y_samples = _posterior_draw_arrays(posterior_draws)
    horizon_seconds = _prediction_horizon_seconds(
        forecast_time_seconds,
        x_samples.shape[1],
    )
    contour_styles = {
        0.5: ("solid", "Per-step density contour (50 %)"),
        0.9: ("dashed", "Per-step density contour (90 %)"),
        0.99: ("dotted", "Per-step density contour (99 %)"),
    }
    selected_probabilities = tuple(region_probabilities)
    if any(probability not in contour_styles for probability in selected_probabilities):
        raise ValueError("region_probabilities must contain supported regions.")
    if not selected_probabilities:
        return []
    if x_samples.shape[0] < 3:
        warnings.warn(
            "At least three posterior draws are required for density contours.",
            UserWarning,
            stacklevel=2,
        )
        return []

    centers = []
    for time_index in range(x_samples.shape[1]):
        x_grid, y_grid, density = _prediction_density_grid(
            x_samples[:, time_index],
            y_samples[:, time_index],
        )
        thresholds = {
            probability: _highest_density_threshold(density, probability)
            for probability in selected_probabilities
        }
        ordered_probabilities = tuple(
            sorted(selected_probabilities, key=thresholds.__getitem__)
        )
        levels = np.asarray(
            [thresholds[probability] for probability in ordered_probabilities],
            dtype=float,
        )
        if np.any(np.diff(levels) <= 0):
            warnings.warn(
                "Posterior draws do not define distinct density contours.",
                UserWarning,
                stacklevel=2,
            )
            continue
        contour_set = axis.contour(
            x_grid,
            y_grid,
            density,
            levels=levels,
            colors=POSTERIOR_COLOR,
            linestyles=[
                contour_styles[probability][0] for probability in ordered_probabilities
            ],
            linewidths=PREDICTION_DENSITY_CONTOUR_LINE_WIDTH,
            alpha=0.9,
            zorder=2,
        )
        group_suffix = "" if group_index is None else f"-g{group_index}"
        contour_set.set_gid(
            f"posterior-predictive-density-contour{group_suffix}-t{time_index}"
        )
        centers.append(
            (
                float(np.mean(x_samples[:, time_index])),
                float(np.mean(y_samples[:, time_index])),
            )
        )

    if annotate_time and centers:
        _label_prediction_horizons(axis, centers, horizon_seconds[: len(centers)])
    return [
        Line2D(
            [],
            [],
            color=POSTERIOR_COLOR,
            linestyle=contour_styles[probability][0],
            linewidth=PREDICTION_DENSITY_CONTOUR_LINE_WIDTH,
            label=contour_styles[probability][1],
        )
        for probability in SUPPORTED_PREDICTION_REGION_LEVELS
        if probability in selected_probabilities
    ]


def _draw_horizon_prediction_density_contours(
    axis,
    posterior_draws,
    *,
    region_probabilities=PREDICTION_REGION_LEVELS,
):
    """Draw one highest-density contour set aggregated across the forecast horizon."""
    x_samples, y_samples = _posterior_draw_arrays(posterior_draws)
    selected_probabilities = tuple(region_probabilities)
    contour_styles = {
        0.5: (
            "solid",
            "Horizon density contour (50 %)",
        ),
        0.9: (
            "dashed",
            "Horizon density contour (90 %)",
        ),
        0.99: ("dotted", "Horizon density contour (99 %)"),
    }
    if any(probability not in contour_styles for probability in selected_probabilities):
        raise ValueError("region_probabilities must contain supported regions.")
    if not selected_probabilities:
        return []

    x_values = x_samples.ravel()
    y_values = y_samples.ravel()
    if x_values.size < 3:
        warnings.warn(
            "At least three posterior positions are required for horizon density contours.",
            UserWarning,
            stacklevel=2,
        )
        return []

    x_grid, y_grid, density = _prediction_density_grid(x_values, y_values)
    thresholds = {
        probability: _highest_density_threshold(density, probability)
        for probability in selected_probabilities
    }
    ordered_probabilities = tuple(
        sorted(selected_probabilities, key=thresholds.__getitem__)
    )
    levels = np.asarray(
        [thresholds[probability] for probability in ordered_probabilities],
        dtype=float,
    )
    if np.any(np.diff(levels) <= 0):
        warnings.warn(
            "Posterior positions do not define distinct horizon density contours.",
            UserWarning,
            stacklevel=2,
        )
        return []
    contour_set = axis.contour(
        x_grid,
        y_grid,
        density,
        levels=levels,
        colors=POSTERIOR_COLOR,
        linestyles=[
            contour_styles[probability][0] for probability in ordered_probabilities
        ],
        linewidths=PREDICTION_DENSITY_CONTOUR_LINE_WIDTH,
        alpha=0.9,
        zorder=2,
    )
    contour_set.set_gid("posterior-predictive-horizon-density-contour")

    return [
        Line2D(
            [],
            [],
            color=POSTERIOR_COLOR,
            linestyle=contour_styles[probability][0],
            linewidth=PREDICTION_DENSITY_CONTOUR_LINE_WIDTH,
            label=contour_styles[probability][1],
        )
        for probability in SUPPORTED_PREDICTION_REGION_LEVELS
        if probability in selected_probabilities
    ]


def _draw_prediction_density_regions(
    axis,
    posterior_draws,
    forecast_time_seconds,
    *,
    annotate_time=True,
    group_index=None,
    region_probabilities=PREDICTION_REGION_LEVELS,
    color_by_time=False,
):
    """Draw per-step KDE regions, optionally identifying time by color and label."""
    x_samples, y_samples = _posterior_draw_arrays(posterior_draws)
    horizon_seconds = _prediction_horizon_seconds(
        forecast_time_seconds,
        x_samples.shape[1],
    )
    selected_probabilities = tuple(region_probabilities)
    region_styles = {
        0.99: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_99_ALPHA,
            "Per-step density region (99 %)",
        ),
        0.9: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_90_ALPHA,
            "Per-step density region (90 %)",
        ),
        0.5: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_50_ALPHA,
            "Per-step density region (50 %)",
        ),
    }
    if any(probability not in region_styles for probability in selected_probabilities):
        raise ValueError("region_probabilities must contain supported regions.")
    if not selected_probabilities:
        return []
    if x_samples.shape[0] < 3:
        warnings.warn(
            "At least three posterior draws are required for density regions.",
            UserWarning,
            stacklevel=2,
        )
        return []

    centers = []
    step_colors = None
    if color_by_time:
        step_colors = _prediction_step_colors(x_samples.shape[1])
    for time_index in range(x_samples.shape[1]):
        x_grid, y_grid, density = _prediction_density_grid(
            x_samples[:, time_index],
            y_samples[:, time_index],
        )
        thresholds = {
            probability: _highest_density_threshold(density, probability)
            for probability in selected_probabilities
        }
        upper_level = np.nextafter(float(np.max(density)), np.inf)
        group_suffix = "" if group_index is None else f"-g{group_index}"
        for probability in reversed(SUPPORTED_PREDICTION_REGION_LEVELS):
            if probability not in selected_probabilities:
                continue
            color, alpha, _ = region_styles[probability]
            if step_colors is not None:
                color = step_colors[time_index]
            density_region = axis.contourf(
                x_grid,
                y_grid,
                density,
                levels=(thresholds[probability], upper_level),
                colors=(color,),
                alpha=alpha,
                zorder=1,
            )
            density_region.set_gid(
                "posterior-predictive-density-region-"
                f"{probability:g}{group_suffix}-t{time_index}"
            )
            if step_colors is not None:
                outline = axis.contour(
                    x_grid,
                    y_grid,
                    density,
                    levels=(thresholds[probability],),
                    colors=(color,),
                    linestyles=PREDICTION_REGION_LINE_STYLES[probability],
                    linewidths=0.9,
                    alpha=0.85,
                    zorder=3,
                )
                outline.set_gid(
                    "posterior-predictive-density-outline-"
                    f"{probability:g}{group_suffix}-t{time_index}"
                )
        centers.append(
            (
                float(np.mean(x_samples[:, time_index])),
                float(np.mean(y_samples[:, time_index])),
            )
        )

    if annotate_time:
        _label_prediction_horizons(
            axis, centers, horizon_seconds, step_colors=step_colors
        )
    return [
        Patch(
            facecolor="0.4" if color_by_time else region_styles[probability][0],
            edgecolor="none",
            alpha=region_styles[probability][1],
            label=region_styles[probability][2],
        )
        for probability in SUPPORTED_PREDICTION_REGION_LEVELS
        if probability in selected_probabilities
    ]


def _draw_horizon_prediction_density_regions(
    axis,
    posterior_draws,
    *,
    region_probabilities=PREDICTION_REGION_LEVELS,
):
    """Draw a density summary aggregated across the complete forecast horizon."""
    x_samples, y_samples = _posterior_draw_arrays(posterior_draws)
    selected_probabilities = tuple(region_probabilities)
    region_styles = {
        0.99: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_99_ALPHA,
            "Horizon density region (99 %)",
        ),
        0.9: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_90_ALPHA,
            "Horizon density region (90 %)",
        ),
        0.5: (
            POSTERIOR_COLOR,
            PREDICTION_REGION_50_ALPHA,
            "Horizon density region (50 %)",
        ),
    }
    if any(probability not in region_styles for probability in selected_probabilities):
        raise ValueError("region_probabilities must contain supported regions.")
    if not selected_probabilities:
        return []

    x_values = x_samples.ravel()
    y_values = y_samples.ravel()
    if x_values.size < 3:
        warnings.warn(
            "At least three posterior positions are required for a prediction funnel.",
            UserWarning,
            stacklevel=2,
        )
        return []

    x_grid, y_grid, density = _prediction_density_grid(x_values, y_values)
    thresholds = {
        probability: _highest_density_threshold(density, probability)
        for probability in selected_probabilities
    }
    upper_level = np.nextafter(float(np.max(density)), np.inf)
    for probability in reversed(SUPPORTED_PREDICTION_REGION_LEVELS):
        if probability not in selected_probabilities:
            continue
        color, alpha, _ = region_styles[probability]
        density_region = axis.contourf(
            x_grid,
            y_grid,
            density,
            levels=(thresholds[probability], upper_level),
            colors=(color,),
            alpha=alpha,
            zorder=1,
        )
        density_region.set_gid(
            f"posterior-predictive-horizon-density-region-{probability:g}"
        )

    return [
        Patch(
            facecolor=region_styles[probability][0],
            edgecolor="none",
            alpha=region_styles[probability][1],
            label=region_styles[probability][2],
        )
        for probability in SUPPORTED_PREDICTION_REGION_LEVELS
        if probability in selected_probabilities
    ]


def _prediction_density_grid(x_values, y_values):
    """Evaluate a smooth two-dimensional posterior density on a fixed grid."""
    samples = np.vstack((x_values, y_values))
    try:
        density_estimate = gaussian_kde(samples)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Posterior draws must span two dimensions for density contours."
        ) from error
    standard_deviations = np.sqrt(np.diag(density_estimate.covariance))
    x_padding, y_padding = np.maximum(3.0 * standard_deviations, 1e-12)
    x_grid, y_grid = np.meshgrid(
        np.linspace(
            float(np.min(x_values) - x_padding),
            float(np.max(x_values) + x_padding),
            PREDICTION_DENSITY_GRID_SIZE,
        ),
        np.linspace(
            float(np.min(y_values) - y_padding),
            float(np.max(y_values) + y_padding),
            PREDICTION_DENSITY_GRID_SIZE,
        ),
    )
    density = density_estimate(np.vstack((x_grid.ravel(), y_grid.ravel()))).reshape(
        x_grid.shape
    )
    return x_grid, y_grid, density


def _highest_density_threshold(density, probability):
    """Return the density cutoff enclosing the requested grid probability mass."""
    density = np.asarray(density, dtype=float)
    if not 0 < probability < 1:
        raise ValueError("probability must be strictly between 0 and 1.")
    if density.ndim != 2 or not np.all(np.isfinite(density)) or np.any(density < 0):
        raise ValueError("density must be a finite non-negative two-dimensional grid.")
    sorted_density = np.sort(density.ravel())[::-1]
    cumulative_mass = np.cumsum(sorted_density)
    cumulative_mass /= cumulative_mass[-1]
    threshold_index = min(
        int(np.searchsorted(cumulative_mass, probability, side="left")),
        sorted_density.size - 1,
    )
    return float(sorted_density[threshold_index])


def _prediction_horizon_seconds(forecast_time_seconds, prediction_count):
    """Return positive future horizons aligned with posterior sample columns."""
    time_values = np.asarray(forecast_time_seconds, dtype=float)
    if (
        time_values.ndim != 1
        or time_values.shape != (prediction_count + 1,)
        or time_values[0] != 0
        or not np.all(np.isfinite(time_values))
        or np.any(np.diff(time_values) <= 0)
    ):
        raise ValueError(
            "forecast_time_seconds must start at zero and contain one increasing "
            "time for every posterior prediction column."
        )
    return time_values[1:]


def _label_forecast_path(axis, forecast_path, horizon_seconds):
    """Label selected future positions along one connected forecast path."""
    x_values, y_values = forecast_path
    prediction_count = len(x_values) - 1
    time_values = np.asarray(horizon_seconds, dtype=float)
    if (
        prediction_count < 1
        or time_values.shape != (prediction_count,)
        or not np.all(np.isfinite(time_values))
        or np.any(time_values <= 0)
        or np.any(np.diff(time_values) <= 0)
    ):
        raise ValueError(
            "forecast_horizon_seconds must contain one positive increasing "
            "value for every future forecast position."
        )
    centers = np.column_stack((x_values[1:], y_values[1:]))
    _label_prediction_horizons(axis, centers, time_values)


def _prediction_step_colors(prediction_count):
    """Return the same forecast-step palette for Bayesian and IMM displays."""
    if prediction_count <= len(PREDICTION_STEP_COLORS):
        return PREDICTION_STEP_COLORS[:prediction_count]
    return plt.get_cmap("turbo")(np.linspace(0.05, 0.95, prediction_count))


def _label_prediction_horizons(axis, centers, horizon_seconds, *, step_colors=None):
    """Label selected horizons, or every step when colors encode forecast time."""
    indices = (
        _selected_time_label_indices(len(horizon_seconds))
        if step_colors is None
        else range(len(horizon_seconds))
    )
    for time_index in indices:
        color = "0.25" if step_colors is None else step_colors[time_index]
        label = f"+{horizon_seconds[time_index]:g} s"
        options = {}
        if step_colors is not None:
            label = f"h={time_index + 1} ({label})"
            options = {
                "bbox": dict(
                    boxstyle="round,pad=0.15", fc="white", ec=color, alpha=0.9
                ),
                "arrowprops": dict(arrowstyle="-", color=color, lw=0.7),
            }
        axis.annotate(
            label,
            centers[time_index],
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=8,
            color=color,
            zorder=6,
            **options,
        )


def _selected_time_label_indices(prediction_count):
    """Select at most three useful, unique horizon labels."""
    if prediction_count <= 3:
        return tuple(range(prediction_count))
    candidates = (0, prediction_count // 2, prediction_count - 1)
    return tuple(sorted(set(candidates)))


def _posterior_draw_arrays(posterior_draws):
    """Return aligned finite matrices of joint position draws."""
    if not isinstance(posterior_draws, (tuple, list)) or len(posterior_draws) != 2:
        raise ValueError("posterior_draws must contain x and y draw matrices.")
    try:
        x_samples = np.asarray(posterior_draws[0], dtype=float)
        y_samples = np.asarray(posterior_draws[1], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "posterior_draws must contain finite x and y draw matrices."
        ) from error
    if (
        x_samples.ndim != 2
        or x_samples.size == 0
        or x_samples.shape != y_samples.shape
        or not np.all(np.isfinite(x_samples))
        or not np.all(np.isfinite(y_samples))
    ):
        raise ValueError(
            "posterior_draws must contain non-empty, finite, aligned matrices."
        )
    return x_samples, y_samples


def _sample_trajectory_indices(draw_count, requested_count, seed):
    """Select the requested posterior paths reproducibly without replacement."""
    if isinstance(requested_count, bool) or not isinstance(requested_count, Integral):
        raise ValueError("max_sample_trajectories must be a non-negative integer.")
    if requested_count < 0:
        raise ValueError("max_sample_trajectories must be a non-negative integer.")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("sample_seed must be an integer.")
    sample_count = min(requested_count, draw_count)
    if sample_count == 0:
        return np.asarray([], dtype=int)
    random_generator = np.random.default_rng(int(seed))
    return np.sort(random_generator.choice(draw_count, sample_count, replace=False))


def _format_decimal_comma(value, *, decimal_places):
    """Format a decimal number using the German decimal separator."""
    return f"{value:.{decimal_places}f}".replace(".", ",")


def _format_general_decimal_comma(value):
    """Format a compact number using the German decimal separator."""
    return f"{value:g}".replace(".", ",")


def _validate_prediction_samples(window, x_samples, y_samples):
    """Validate posterior matrices against the selected prediction window."""
    expected_count = len(np.asarray(window.time_seconds[window.prediction_slice]))
    if (
        x_samples.ndim != 2
        or x_samples.shape != y_samples.shape
        or x_samples.shape[0] == 0
        or x_samples.shape[1] != expected_count
        or not np.all(np.isfinite(x_samples))
        or not np.all(np.isfinite(y_samples))
    ):
        raise ValueError(
            "Posterior position variables must contain aligned finite draws "
            "matching the prediction window."
        )


def _validate_plot_mode(plot_mode):
    """Return one supported posterior-predictive plot mode."""
    if not isinstance(plot_mode, str):
        raise ValueError("plot_mode must be 'evaluation' or 'operational'.")
    plot_mode = plot_mode.strip().lower()
    if plot_mode not in {"evaluation", "operational"}:
        raise ValueError("plot_mode must be 'evaluation' or 'operational'.")
    return plot_mode


def normalize_plot_coordinate_mode(coordinate_mode):
    """Return a supported coordinate mode or warn and fall back to meters."""
    if isinstance(coordinate_mode, str):
        normalized_mode = coordinate_mode.strip().lower()
        if normalized_mode in PLOT_COORDINATE_MODES:
            return normalized_mode
    warnings.warn(
        f"Invalid plot coordinate mode {coordinate_mode!r}; falling back to 'm'. "
        "Use 'm', 'km', or 'gps'.",
        UserWarning,
        stacklevel=2,
    )
    return "m"


def _coordinate_plot_spec(window, coordinate_mode):
    """Return axis labels and a physically meaningful display aspect."""
    if coordinate_mode == "m":
        return "Ostposition x [m]", "Nordposition y [m]", 1.0
    if coordinate_mode == "km":
        return "Ostposition x [km]", "Nordposition y [km]", 1.0

    _, reference_latitude = _reference_gps_coordinates(window)
    spatial_aspect = 1.0 / np.cos(np.radians(reference_latitude))
    return "Längengrad [°]", "Breitengrad [°]", float(spatial_aspect)


def _convert_plot_coordinates(
    window,
    x_meters,
    y_meters,
    *,
    coordinate_mode,
):
    """Convert aligned local-meter values solely for plot presentation."""
    x_meters = np.asarray(x_meters, dtype=float)
    y_meters = np.asarray(y_meters, dtype=float)
    if (
        x_meters.size == 0
        or x_meters.shape != y_meters.shape
        or not np.all(np.isfinite(x_meters))
        or not np.all(np.isfinite(y_meters))
    ):
        raise ValueError(
            "Plot coordinates must contain non-empty, finite, aligned values."
        )
    if coordinate_mode == "m":
        return x_meters, y_meters
    if coordinate_mode == "km":
        return (
            x_meters / coordinates.METERS_PER_KILOMETER,
            y_meters / coordinates.METERS_PER_KILOMETER,
        )

    reference_longitude, reference_latitude = _reference_gps_coordinates(window)
    longitude, latitude = coordinates.local_to_gps_coordinates(
        x_meters.ravel(),
        y_meters.ravel(),
        reference_longitude,
        reference_latitude,
        unit="m",
    )
    return longitude.reshape(x_meters.shape), latitude.reshape(y_meters.shape)


def _reference_gps_coordinates(window):
    """Return the GPS origin stored with a trajectory window."""
    try:
        reference_longitude = float(window.reference_longitude)
        reference_latitude = float(window.reference_latitude)
    except (AttributeError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "coordinate_mode='gps' requires finite reference_longitude and "
            "reference_latitude values on the trajectory window."
        ) from error
    if (
        not np.isfinite(reference_longitude)
        or not np.isfinite(reference_latitude)
        or not -90 < reference_latitude < 90
    ):
        raise ValueError(
            "coordinate_mode='gps' requires finite reference_longitude and "
            "reference_latitude values, with latitude between -90 and 90 degrees."
        )
    return reference_longitude, reference_latitude


def _prediction_variable_names(variable_names):
    """Return two validated posterior prediction variable names."""
    if (
        not isinstance(variable_names, (tuple, list))
        or len(variable_names) != 2
        or not all(isinstance(name, str) and name.strip() for name in variable_names)
    ):
        raise ValueError(
            "state_prediction_variable_names must contain non-empty x and y names."
        )
    return tuple(name.strip() for name in variable_names)


def _resolve_observed_position_values(window, observed_position_values):
    """Return finite observed positions, optionally overriding window values."""
    if observed_position_values is None:
        observed = window.observed_slice
        return (
            np.asarray(window.x_meters[observed], dtype=float),
            np.asarray(window.y_meters[observed], dtype=float),
        )
    if (
        not isinstance(observed_position_values, (tuple, list))
        or len(observed_position_values) != 2
    ):
        raise ValueError(
            "observed_position_values must contain observed x and y values."
        )
    observed_x = np.asarray(observed_position_values[0], dtype=float)
    observed_y = np.asarray(observed_position_values[1], dtype=float)
    expected_shape = (window.observation_count,)
    if (
        observed_x.shape != expected_shape
        or observed_y.shape != expected_shape
        or not np.all(np.isfinite(observed_x))
        or not np.all(np.isfinite(observed_y))
    ):
        raise ValueError(
            "observed_position_values must contain finite x and y vectors "
            "matching window.observation_count."
        )
    return observed_x, observed_y


def _path_collection(name, paths, *, require_non_empty=False):
    """Return a validated tuple of finite x/y path pairs."""
    if isinstance(paths, (str, bytes)):
        raise ValueError(f"{name} must contain x/y path pairs.")
    try:
        paths = tuple(paths)
    except TypeError as error:
        raise ValueError(f"{name} must contain x/y path pairs.") from error
    if require_non_empty and not paths:
        raise ValueError(f"{name} must contain at least one path.")
    return tuple(
        _path_arrays(f"{name}[{index}]", path) for index, path in enumerate(paths)
    )


def _path_arrays(name, path):
    """Return one non-empty finite x/y path with aligned one-dimensional arrays."""
    if not isinstance(path, (tuple, list)) or len(path) != 2:
        raise ValueError(f"{name} must contain x and y values.")
    try:
        x_values = np.asarray(path[0], dtype=float)
        y_values = np.asarray(path[1], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite x and y values.") from error
    if (
        x_values.ndim != 1
        or y_values.ndim != 1
        or x_values.size == 0
        or x_values.shape != y_values.shape
        or not np.all(np.isfinite(x_values))
        or not np.all(np.isfinite(y_values))
    ):
        raise ValueError(
            f"{name} must contain non-empty, finite, aligned x and y vectors."
        )
    return x_values, y_values


def _non_empty_text(name, value):
    """Return stripped non-empty plot text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _positive_finite_number(name, value):
    """Return a plotting value that is finite and strictly positive."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number.")
    return float(value)
