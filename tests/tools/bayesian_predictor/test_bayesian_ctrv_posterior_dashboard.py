"""Tests for the combined Bayesian CTRV posterior dashboard."""

import importlib
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import (
    FigureCanvasBase,
    KeyEvent,
    MouseEvent,
    NavigationToolbar2,
    ResizeEvent,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

import bayestraj.inference.configuration as inference
import bayestraj.inference.ctrv_smc as smc
import bayestraj.inference.particle_utils as particle_utils
import bayestraj.models.bayesian_ctrv as bayesian_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("figure_size", [(11, 8), (10, 6), (9.5, 5.5)])
@pytest.mark.parametrize("dpi", [100, 150])
def test_dashboard_labels_clear_adjacent_panels_and_controls(figure_size, dpi):
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=figure_size, dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(count, _dashboard_samples()),
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        for group_index in (0, 1):
            navigator.group_selector.set_active(group_index)
            canvas.draw()
            _assert_dashboard_vertical_spacing(navigator, canvas.get_renderer())
    finally:
        navigator.disconnect()


def test_dashboard_keeps_the_trajectory_plot_box_and_linear_speed_axis():
    dashboard = _load_dashboard_module()
    figure = Figure(figsize=(15, 8.5), dpi=100)
    canvas = FigureCanvasAgg(figure)
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 50.0],
        reference_y=[0.0, 20.0],
        observed_x=[0.0, 50.0],
        observed_y=[0.0, 20.0],
    )
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(count, _dashboard_samples()),
        maximum_observation_count=2,
        figure=figure,
    )
    try:
        canvas.draw()

        assert navigator.posterior_axes[0].get_xscale() == "linear"
        assert navigator.trajectory_axis.get_position().bounds == pytest.approx(
            navigator.trajectory_axis.get_subplotspec().get_position(figure).bounds
        )
    finally:
        navigator.disconnect()


def test_dashboard_updates_do_not_include_track_recovery_state():
    dashboard = _load_dashboard_module()

    assert "track_lost" not in dashboard.PosteriorDashboardUpdate.__dataclass_fields__
    assert (
        "reinitialization_count"
        not in dashboard.PosteriorDashboardUpdate.__dataclass_fields__
    )
    assert not hasattr(dashboard, "OnlinePredictiveDiagnostics")


def test_dashboard_exposes_radar_covariance_and_prediction_only_status():
    dashboard = _load_dashboard_module()
    accepted = dashboard.PosteriorDashboardUpdate(
        2,
        _dashboard_samples(),
        radar_tracking_active=True,
        radar_detection_id=5,
        radar_cycle_counter=42,
        radar_nis=1.25,
        radar_measurement_covariance=[[4.0, 0.5], [0.5, 9.0]],
    )
    missed = dashboard.PosteriorDashboardUpdate(
        3,
        _dashboard_samples(),
        radar_tracking_active=True,
        radar_cycle_counter=43,
    )

    accepted_diagnostics = dashboard.radar_association_diagnostics_at({2: accepted}, 2)
    missed_diagnostics = dashboard.radar_association_diagnostics_at({3: missed}, 3)

    assert accepted_diagnostics.detection_id == 5
    assert accepted_diagnostics.cycle_counter == 42
    assert missed_diagnostics.cycle_counter == 43
    assert accepted_diagnostics.nis == 1.25
    np.testing.assert_allclose(
        accepted_diagnostics.measurement_covariance,
        [[4.0, 0.5], [0.5, 9.0]],
    )
    assert accepted_diagnostics.status == "accepted"
    assert missed_diagnostics.status == "prediction_only"
    assert missed_diagnostics.measurement_covariance is None


def test_noise_axes_use_decimal_labels_on_logarithmic_scales():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=(15, 8.5), dpi=100)
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
        ),
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        navigator.group_selector.set_active(1)

        for axis in navigator.posterior_axes:
            formatter = axis.xaxis.get_major_formatter()
            assert axis.get_xscale() == "log"
            assert [formatter(value) for value in (0.01, 0.1, 1.0, 10.0)] == [
                "0.01",
                "0.1",
                "1",
                "10",
            ]
    finally:
        navigator.disconnect()


def _assert_dashboard_vertical_spacing(navigator, renderer):
    minimum_gap = renderer.points_to_pixels(6)
    for upper, lower in zip(
        navigator.posterior_axes[:-1], navigator.posterior_axes[1:], strict=True
    ):
        gap = (
            upper.xaxis.label.get_window_extent(renderer).y0
            - lower.title.get_window_extent(renderer).y1
        )
        assert gap >= minimum_gap, f"Posterior-panel label gap: {gap:.1f}px"
    label_bottom = (
        navigator.posterior_axes[-1].xaxis.label.get_window_extent(renderer).y0
    )
    controls_top = navigator.group_selector.ax.get_tightbbox(renderer).y1
    assert label_bottom - controls_top >= minimum_gap, (
        f"Posterior/control gap: {label_bottom - controls_top:.1f}px"
    )
    follow_bounds = navigator.follow_checkbox.ax.get_tightbbox(renderer)
    trajectory_label = navigator.trajectory_axis.xaxis.label.get_window_extent(renderer)
    assert trajectory_label.y0 - follow_bounds.y1 >= minimum_gap
    playback_bounds = navigator.playback_button.ax.get_tightbbox(renderer)
    assert follow_bounds.y0 - playback_bounds.y1 >= minimum_gap
    label_bounds = navigator.follow_checkbox.labels[0].get_window_extent(renderer)
    assert label_bounds.x1 <= navigator.follow_checkbox.ax.bbox.x1


@pytest.mark.parametrize("figure_size", [(7.68, 7.68), (9.5, 5.5)])
@pytest.mark.parametrize("dpi", [100, 150])
def test_dashboard_keeps_y_label_and_follow_control_visible(figure_size, dpi):
    """Catch clipped trajectory labels and an unusably small follow toggle."""
    dashboard = _load_dashboard_module()
    figure = Figure(figsize=figure_size, dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(count, _dashboard_samples()),
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        canvas.draw()
        renderer = canvas.get_renderer()
        y_label_bounds = navigator.trajectory_axis.yaxis.label.get_window_extent(
            renderer
        )
        assert y_label_bounds.x0 >= renderer.points_to_pixels(4)
        marker_area = navigator.follow_checkbox._frames.get_sizes()[0]
        assert np.sqrt(marker_area) >= 14
    finally:
        navigator.disconnect()


@pytest.mark.parametrize("dpi", [100, 150])
def test_dashboard_keeps_y_label_visible_with_wide_coordinate_ticks(dpi):
    """Wide meter tick labels must not push the trajectory label off-canvas."""
    dashboard = _load_dashboard_module()
    figure = Figure(figsize=(7.16, 7.16), dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    trajectory = dashboard.PosteriorDashboardTrajectory(
        [-2500, -1000, 800, 3200],
        [3000, 1400, -900, -3100],
        [-2400, -900, 900, 3100],
        [2900, 1350, -850, -3000],
    )
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(count, _dashboard_samples()),
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        canvas.draw()
        label_bounds = navigator.trajectory_axis.yaxis.label.get_window_extent(
            canvas.get_renderer()
        )
        assert label_bounds.x0 >= canvas.get_renderer().points_to_pixels(12)
    finally:
        navigator.disconnect()


def test_dashboard_displays_trajectory_and_forecast_in_kilometres():
    """Kilometre mode converts every spatial artist while keeping the posterior stage."""
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
    )
    forecast = dashboard.PosteriorDashboardForecast(
        [10, 20],
        [[1500, 500], [2000, 1000]],
        [[[1400, 400], [1900, 900]]],
    )
    loads = []

    def load(observation_count):
        loads.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
            forecast=forecast,
        )

    figure = Figure()
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=4,
        figure=figure,
        coordinate_display_mode="km",
        prediction_count=2,
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        reference_line = next(
            line
            for line in navigator.trajectory_axis.lines
            if line.get_label() == "Reference trajectory"
        )
        mean_line = next(
            line
            for line in navigator.trajectory_axis.lines
            if line.get_label() == "Forecast (mean)"
        )
        assert reference_line.get_xdata() == pytest.approx([0, 1, 2, 3])
        assert reference_line.get_ydata() == pytest.approx([0, 1, 2, 3])
        assert mean_line.get_xdata() == pytest.approx([1.4, 1.9])
        assert mean_line.get_ydata() == pytest.approx([0.4, 0.9])
        assert navigator.trajectory_axis.get_xlabel() == "Easting x [km]"
        assert navigator.trajectory_axis.get_ylabel() == "Northing y [km]"
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]
        assert "Possible future trajectories (n = 1)" in legend_labels
        assert loads == [1]
    finally:
        navigator.disconnect()


@pytest.mark.parametrize("display_samples", [0, 1])
def test_forecast_mean_uses_all_posterior_draws_not_the_display_subset(display_samples):
    dashboard = _load_dashboard_module()
    posterior = np.array(
        [
            [[0, 0], [1, 1]],
            [[0, 0], [1, 1]],
            [[9, 12], [10, 13]],
        ],
        dtype=float,
    )
    forecast = dashboard.PosteriorDashboardForecast(
        [1, 2],
        [[0, 0], [1, 1]],
        posterior[2 : 2 + display_samples],
        posterior_positions=posterior,
    )
    posterior[:] = 99
    np.testing.assert_array_equal(forecast.mean_positions, [[3, 4], [4, 5]])
    np.testing.assert_array_equal(forecast.median_positions, [[0, 0], [1, 1]])
    assert not forecast.mean_positions.flags.writeable


def test_legacy_forecast_without_any_draws_does_not_invent_a_mean():
    dashboard = _load_dashboard_module()
    forecast = dashboard.PosteriorDashboardForecast([1], [[2, 3]], np.empty((0, 1, 2)))
    assert forecast.mean_positions is None


@pytest.mark.parametrize("coordinate_mode", ["m", "km"])
@pytest.mark.parametrize("forecast_enabled", [False, True])
def test_forecast_mean_and_median_toggle_independently_without_inference(
    coordinate_mode, forecast_enabled
):
    dashboard = _load_dashboard_module()
    posterior = np.array(
        [
            [[0, 0], [1000, 1000]],
            [[0, 0], [1000, 1000]],
            [[9000, 12000], [10000, 13000]],
        ]
    )
    forecast = (
        dashboard.PosteriorDashboardForecast(
            [1, 2],
            [[0, 0], [1000, 1000]],
            np.empty((0, 2, 2)),
            posterior_positions=posterior,
        )
        if forecast_enabled
        else None
    )
    loads = []

    def load(count):
        loads.append(count)
        return dashboard.PosteriorDashboardUpdate(
            count, _dashboard_samples(), forecast=forecast
        )

    trajectory = dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4))
    figure = Figure()
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load,
        figure=figure,
        maximum_observation_count=4,
        prediction_count=2 if forecast_enabled else 0,
        coordinate_display_mode=coordinate_mode,
        prediction_region_style="none",
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        before = dashboard.analysis_metrics_at(
            trajectory, navigator._updates_by_count, 1
        )
        lines = {line.get_label(): line for line in navigator.trajectory_axis.lines}
        assert ("Forecast (mean)" in lines) == forecast_enabled
        assert "Forecast (median)" not in lines
        if forecast_enabled:
            assert lines["Forecast (mean)"].get_linestyle() == "-"
        assert navigator.show_forecast_points is True
        for show_median, show_mean, show_points in [
            (True, False, True),
            (False, True, True),
            (True, True, False),
            (True, True, True),
            (False, False, False),
        ]:
            navigator.set_display_options(
                show_legend=True,
                show_reference_trajectory=True,
                show_observed_trajectory=True,
                show_current_position=True,
                show_sample_trajectories=False,
                show_median_forecast=show_median,
                show_mean_forecast=show_mean,
                show_forecast_points=show_points,
                show_prediction_region_50=False,
                show_prediction_region_90=False,
            )
            lines = {line.get_label(): line for line in navigator.trajectory_axis.lines}
            assert ("Forecast (median)" in lines) == (forecast_enabled and show_median)
            assert ("Forecast (mean)" in lines) == (forecast_enabled and show_mean)
            if forecast_enabled:
                for label in ("Forecast (median)", "Forecast (mean)"):
                    if label in lines:
                        assert lines[label].get_marker() == (
                            "o" if show_points else "None"
                        )
                        assert lines[label].get_markersize() == 3
                scale = 0.001 if coordinate_mode == "km" else 1.0
                if show_mean:
                    np.testing.assert_allclose(
                        lines["Forecast (mean)"].get_xydata(),
                        np.array([[3000, 4000], [4000, 5000]]) * scale,
                    )
                if show_median:
                    np.testing.assert_allclose(
                        lines["Forecast (median)"].get_xydata(),
                        np.array([[0, 0], [1000, 1000]]) * scale,
                    )
                if show_mean and show_median:
                    assert (
                        lines["Forecast (mean)"].get_linestyle()
                        != lines["Forecast (median)"].get_linestyle()
                    )
            assert (
                dashboard.analysis_metrics_at(
                    trajectory, navigator._updates_by_count, 1
                )
                == before
            )
        assert loads == [1]
        assert navigator._updates_by_count[1].forecast is forecast
    finally:
        navigator.disconnect()


def test_dashboard_falls_back_to_metres_when_gps_is_requested():
    """Processed trajectories cannot be displayed as GPS coordinates."""
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
        [0, 1000, 2000, 3000],
    )
    loads = []

    def load(observation_count):
        loads.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count, _dashboard_samples()
        )

    figure = Figure()
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        with pytest.warns(UserWarning, match="Invalid plot coordinate mode"):
            navigator.set_coordinate_display_mode("gps")
        reference_line = next(
            line
            for line in navigator.trajectory_axis.lines
            if line.get_label() == "Reference trajectory"
        )
        np.testing.assert_allclose(reference_line.get_xdata(), trajectory.reference_x)
        np.testing.assert_allclose(reference_line.get_ydata(), trajectory.reference_y)
        assert navigator.trajectory_axis.get_xlabel() == "Easting x [m]"
        assert navigator.trajectory_axis.get_ylabel() == "Northing y [m]"
        assert navigator.observation_count == 1
        assert loads == [1]
    finally:
        navigator.disconnect()


def test_dashboard_starts_in_metres_when_given_gps_display_mode():
    """The legacy GPS mode normalizes to the local processed-data view."""
    dashboard = _load_dashboard_module()
    with pytest.warns(UserWarning, match="Invalid plot coordinate mode"):
        figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
            dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
            bayesian_model.BayesianCTRVPriors(),
            lambda count: dashboard.PosteriorDashboardUpdate(
                count, _dashboard_samples()
            ),
            maximum_observation_count=4,
            figure=Figure(),
            coordinate_display_mode="gps",
        )
    try:
        assert navigator.coordinate_display_mode == "m"
    finally:
        plt.close(figure)


@pytest.fixture(params=["standalone", "embedded"])
def follow_dashboard(request):
    dashboard = _load_dashboard_module()
    figure = None
    if request.param == "embedded":
        figure = Figure(figsize=(11, 8))
        FigureCanvasAgg(figure)
    loads = []

    def load(count):
        loads.append(count)
        return dashboard.PosteriorDashboardUpdate(count, _dashboard_samples())

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(
            [0, 20, 60],
            [0, 30, 10],
            [10, 30, 65],
            [-10, 20, 5],
        ),
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=3,
        figure=figure,
    )
    try:
        yield figure, navigator, loads
    finally:
        navigator.disconnect()
        plt.close(figure)


def _view_limits(navigator):
    return np.array(
        [navigator.trajectory_axis.get_xlim(), navigator.trajectory_axis.get_ylim()]
    )


def test_route_zoom_and_resize_do_not_emit_fixed_limit_warnings(
    follow_dashboard, caplog
):
    figure, navigator, loads = follow_dashboard
    canvas = figure.canvas
    caplog.clear()
    navigator.slider.set_val(1)
    navigator.show_selected_observation_count(None)
    for size in ((10, 6), (14, 9), (11, 8)):
        figure.set_size_inches(*size)
        canvas.draw()
    axis = navigator.trajectory_axis
    toolbar = NavigationToolbar2(canvas)
    toolbar.zoom()
    box = axis.get_window_extent()
    frame_size = np.array([box.width, box.height])
    previous_span = np.ptp(axis.get_xlim())
    start = (box.x0 + 0.3 * box.width, box.y0 + 0.2 * box.height)
    end = (box.x0 + 0.5 * box.width, box.y0 + 0.6 * box.height)
    toolbar.press_zoom(MouseEvent("button_press_event", canvas, *start, button=1))
    toolbar.release_zoom(MouseEvent("button_release_event", canvas, *end, button=1))
    canvas.draw()
    new_box = axis.get_window_extent()
    np.testing.assert_allclose([new_box.width, new_box.height], frame_size)
    assert np.ptp(axis.get_xlim()) < previous_span
    assert np.ptp(axis.get_ylim()) / np.ptp(axis.get_xlim()) == pytest.approx(
        new_box.height / new_box.width
    )
    toolbar.back()
    canvas.draw()
    toolbar.forward()
    canvas.draw()
    assert loads == [1]
    assert not any("Ignoring fixed" in record.message for record in caplog.records)


def test_hidden_settings_show_both_posterior_groups(follow_dashboard):
    figure, navigator, _ = follow_dashboard
    figure.canvas.draw()
    assert navigator.posterior_display_mode == "compact"
    assert navigator.group_selector.ax.get_visible()
    assert not any(
        axis.get_visible() for axis in navigator.posterior_axes_by_group["noise"]
    )
    compact_trajectory_position = navigator.trajectory_axis.get_position()
    compact_posterior_position = navigator.posterior_axes[0].get_position()
    assert compact_trajectory_position.width > compact_posterior_position.width

    navigator.set_posterior_display_mode("expanded")
    figure.canvas.draw()
    motion_axes = navigator.posterior_axes_by_group["motion"]
    noise_axes = navigator.posterior_axes_by_group["noise"]

    assert navigator.posterior_display_mode == "expanded"
    assert navigator.group_selector.ax.get_visible()
    assert navigator.group_selector._buttons.get_visible()
    assert all(label.get_visible() for label in navigator.group_selector.labels)
    assert all(axis.get_visible() for axis in (*motion_axes, *noise_axes))
    assert motion_axes[0].get_title() == "Initial speed prior"
    assert motion_axes[1].get_title() == "Initial heading prior"
    assert motion_axes[2].get_title() == "Initial turn-rate prior"
    assert [axis.get_title() for axis in noise_axes] == [
        "Initial position-observation-noise prior",
        "Initial speed-process-noise prior",
        "Initial turn-rate-process-noise prior",
    ]
    assert motion_axes[0].get_position().x1 < noise_axes[0].get_position().x0
    assert navigator.trajectory_axis.get_position().width == pytest.approx(
        compact_trajectory_position.width
    )

    navigator.slider.set_val(1)
    navigator.show_selected_observation_count(None)
    assert [axis.get_title() for axis in motion_axes] == [
        "Initial speed prior",
        "Initial heading prior",
        "Initial turn-rate prior",
    ]
    assert all(
        [line.get_label() for line in axis.lines] == ["Initial prior"]
        for axis in motion_axes
    )
    assert all(
        [line.get_label() for line in axis.lines] == ["Initial prior"]
        for axis in noise_axes
    )

    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    assert [axis.get_title() for axis in motion_axes] == [
        "Speed posterior",
        "Heading posterior",
        "Turn-rate posterior",
    ]
    assert [line.get_label() for line in motion_axes[2].lines] == [
        "Initial prior",
        "Posterior density",
    ]
    assert [axis.get_title() for axis in noise_axes] == [
        "Position-observation-noise posterior",
        "Speed-process-noise posterior",
        "Turn-rate-process-noise posterior",
    ]

    navigator.slider.set_val(3)
    navigator.show_selected_observation_count(None)
    assert motion_axes[2].get_title() == "Turn-rate posterior"

    navigator.set_posterior_display_mode("compact")
    figure.canvas.draw()
    assert navigator.posterior_display_mode == "compact"
    assert navigator.group_selector.ax.get_visible()
    assert navigator.group_selector._buttons.get_visible()
    assert all(label.get_visible() for label in navigator.group_selector.labels)
    assert not any(axis.get_visible() for axis in noise_axes)


def test_follow_ship_starts_with_a_focused_100m_view(follow_dashboard):
    figure, navigator, loads = follow_dashboard
    assert navigator.follow_checkbox.get_status() == [True]
    navigator.slider.set_val(1)
    navigator.show_selected_observation_count(None)
    posterior_line = navigator.posterior_axes[0].lines[-1]

    np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [10, -10])
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(100)
    assert navigator.posterior_axes[0].lines[-1] is posterior_line
    assert loads == [1]

    navigator.toggle_playback(None)
    navigator.advance_playback()
    np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [30, 20])
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(100)
    navigator.pause_playback()
    navigator.slider.set_val(3)
    navigator.show_selected_observation_count(None)
    np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [65, 5])
    navigator.handle_key_press(KeyEvent("key_press_event", figure.canvas, key="left"))
    np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [30, 20])
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(100)
    assert loads == [1, 2, 3]


def test_show_settings_checkbox_sits_beside_follow_ship_and_reports_changes():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    visibility_changes = []
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
        ),
        maximum_observation_count=4,
        figure=figure,
        settings_visible=True,
        on_settings_visibility_change=visibility_changes.append,
    )
    try:
        figure.canvas.draw()
        follow_position = navigator.follow_checkbox.ax.get_position()
        settings_position = navigator.settings_checkbox.ax.get_position()

        assert navigator.settings_checkbox.labels[0].get_text() == "Show settings"
        assert navigator.settings_checkbox.get_status() == [True]
        assert settings_position.x0 >= follow_position.x1
        assert settings_position.y0 == pytest.approx(follow_position.y0)

        navigator.settings_checkbox.set_active(0)
        assert visibility_changes == [False]

        navigator.set_settings_visible(True)
        assert navigator.settings_checkbox.get_status() == [True]
        assert visibility_changes == [False]
    finally:
        navigator.disconnect()


def test_follow_ship_preserves_manual_zoom_and_resets_when_disabled(follow_dashboard):
    figure, navigator, loads = follow_dashboard
    navigator.slider.set_val(1)
    navigator.show_selected_observation_count(None)
    navigator.trajectory_axis.set_xlim(0, 8)
    navigator.trajectory_axis.set_ylim(-4, 4)
    figure.canvas.draw()
    spans = np.diff(_view_limits(navigator), axis=1)
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [30, 20])
    np.testing.assert_allclose(np.diff(_view_limits(navigator), axis=1), spans)
    navigator.follow_checkbox.set_active(0)
    reset_view = _view_limits(navigator)
    assert reset_view[0, 0] <= 0 <= reset_view[0, 1]
    assert reset_view[0, 0] <= 60 <= reset_view[0, 1]
    assert reset_view[1, 0] <= -10 <= reset_view[1, 1]
    assert reset_view[1, 0] <= 30 <= reset_view[1, 1]
    navigator.slider.set_val(3)
    navigator.show_selected_observation_count(None)
    np.testing.assert_allclose(_view_limits(navigator), reset_view)


def test_follow_ship_focus_uses_100m_in_km_display(follow_dashboard):
    _, navigator, _ = follow_dashboard
    navigator.slider.set_val(1)
    navigator.show_selected_observation_count(None)
    navigator.set_coordinate_display_mode("km")

    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(0.1)


def test_follow_checkbox_click_does_not_navigate_and_disconnects(follow_dashboard):
    figure, navigator, loads = follow_dashboard
    toolbar = NavigationToolbar2(figure.canvas)
    toolbar.zoom()
    navigator.toggle_playback(None)
    figure.canvas.draw()
    label = navigator.follow_checkbox.labels[0].get_window_extent(
        figure.canvas.get_renderer()
    )

    def click():
        for name in ("button_press_event", "button_release_event"):
            MouseEvent(
                name,
                figure.canvas,
                (label.x0 + label.x1) / 2,
                (label.y0 + label.y1) / 2,
                button=1,
            )._process()

    click()
    assert navigator.follow_checkbox.get_status() == [False]
    assert navigator.is_playing
    assert navigator.observation_count == 0
    assert loads == []
    navigator.disconnect()
    click()
    assert navigator.follow_checkbox.get_status() == [False]


def test_follow_ship_waits_for_displayed_async_result_and_respects_pause():
    dashboard = _load_dashboard_module()
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    requests = []
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(
            [0, 20, 60],
            [0, 30, 10],
            [10, 30, 65],
            [-10, 20, 5],
        ),
        bayesian_model.BayesianCTRVPriors(),
        maximum_observation_count=3,
        figure=figure,
        request_update=requests.append,
    )
    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(1, _dashboard_samples())
        )
        navigator.toggle_playback(None)
        navigator.advance_playback()
        assert navigator.is_waiting
        previous_requests = list(requests)
        assert requests == previous_requests
        np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [10, -10])
        frozen_view = _view_limits(navigator)
        navigator.pause_playback()
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(2, _dashboard_samples())
        )
        np.testing.assert_allclose(_view_limits(navigator), frozen_view)
        assert navigator.observation_count == 1
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        np.testing.assert_allclose(_view_limits(navigator).mean(axis=1), [30, 20])
    finally:
        navigator.disconnect()


def test_dashboard_spacing_tracks_canvas_resize_without_loading_updates():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=(11, 8))
    canvas = FigureCanvasAgg(figure)
    requests = []
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        figure=figure,
        maximum_observation_count=4,
        request_update=requests.append,
    )
    try:
        for figure_size in ((9.5, 5.5), (14, 9), (10, 6)):
            figure.set_size_inches(*figure_size)
            ResizeEvent("resize_event", canvas)._process()
            canvas.draw()
            _assert_dashboard_vertical_spacing(navigator, canvas.get_renderer())
        assert requests == []
        assert navigator.observation_count == 0
    finally:
        navigator.disconnect()


def test_dashboard_spacing_survives_toolbar_navigation_after_resize():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=(11, 8))
    canvas = FigureCanvasAgg(figure)
    toolbar = NavigationToolbar2(canvas)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        figure=figure,
        maximum_observation_count=4,
        request_update=lambda _: None,
    )
    try:
        canvas.draw()
        toolbar.push_current()
        navigator.trajectory_axis.set_xlim(0.5, 2.0)
        toolbar.push_current()
        figure.set_size_inches(9.5, 5.5)
        ResizeEvent("resize_event", canvas)._process()
        for navigate in (toolbar.home, toolbar.forward, toolbar.back):
            navigate()
            canvas.draw()
            _assert_dashboard_vertical_spacing(navigator, canvas.get_renderer())
    finally:
        navigator.disconnect()


def test_embedded_async_navigation_waits_caches_and_preserves_pause():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    trajectory = dashboard.PosteriorDashboardTrajectory(
        coordinates, coordinates, coordinates, coordinates
    )
    requests = []
    supplied_figure = Figure()
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        None,
        maximum_observation_count=4,
        figure=supplied_figure,
        request_update=requests.append,
    )
    assert figure is supplied_figure
    navigator.follow_checkbox.set_active(0)
    navigator.toggle_playback(None)
    navigator.advance_playback()
    navigator.advance_playback()
    assert navigator.observation_count == 0
    assert navigator.requested_observation_count == 1
    assert requests == [1]
    navigator.handle_key_press(KeyEvent("key_press_event", figure.canvas, key="left"))
    assert not navigator.is_waiting
    assert requests[-1] == 0
    navigator.toggle_playback(None)
    navigator.advance_playback()
    navigator.pause_playback()
    navigator.accept_update(dashboard.PosteriorDashboardUpdate(1, _dashboard_samples()))
    assert navigator.observation_count == 0
    assert not navigator.is_waiting
    navigator.trajectory_axis.set_xlim(0.5, 2.0)
    navigator.toggle_playback(None)
    navigator.advance_playback()
    assert navigator.observation_count == 1
    assert navigator.trajectory_axis.get_xlim() == (0.5, 2.0)
    navigator.slider.set_val(4)
    navigator.show_selected_observation_count(None)
    for count in (2, 3):
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(count, _dashboard_samples())
        )
        assert navigator.observation_count == 1
    navigator.accept_update(dashboard.PosteriorDashboardUpdate(4, _dashboard_samples()))
    assert navigator.observation_count == 4
    navigator.disconnect()
    assert not navigator.is_playing


def test_resize_suspension_retains_playback_and_honors_a_manual_pause():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    requests = []
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        maximum_observation_count=4,
        figure=Figure(),
        request_update=requests.append,
    )
    try:
        navigator.toggle_playback(None)
        navigator.set_suspended(True)
        navigator.advance_playback()
        assert navigator.is_playing
        assert navigator.observation_count == 0
        assert not requests
        navigator.set_suspended(False)
        navigator.advance_playback()
        assert requests == [1]
        navigator.set_suspended(True)
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(1, _dashboard_samples())
        )
        assert navigator.observation_count == 0
        assert 1 in navigator._updates_by_count
        navigator.set_suspended(False)
        assert navigator.observation_count == 1
        navigator.set_suspended(True)
        navigator.pause_playback()
        navigator.set_suspended(False)
        assert not navigator.is_playing
        assert navigator.observation_count == 1
    finally:
        navigator.disconnect()


def test_playback_callback_reports_pause_completion_and_disconnect():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    states = []
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        maximum_observation_count=1,
        figure=Figure(),
        request_update=lambda _count: None,
        on_playback_change=states.append,
    )
    try:
        assert states == []
        navigator.toggle_playback(None)
        navigator.handle_key_press(KeyEvent("key_press_event", figure.canvas, key=" "))
        assert states == [True, False]
        navigator.toggle_playback(None)
        navigator.advance_playback()
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(1, _dashboard_samples())
        )
        assert states == [True, False, True, False]
        navigator.toggle_playback(None)
        navigator.disconnect()
        assert states == [True, False, True, False, True, False]
    finally:
        navigator.disconnect()


def test_async_playback_stops_after_final_result_not_when_requested():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(2.0)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        maximum_observation_count=1,
        figure=Figure(),
        request_update=lambda _: None,
    )
    navigator.toggle_playback(None)
    navigator.advance_playback()
    assert navigator.is_playing
    assert navigator.is_waiting
    navigator.accept_update(dashboard.PosteriorDashboardUpdate(1, _dashboard_samples()))
    assert navigator.observation_count == 1
    assert not navigator.is_playing
    navigator.disconnect()


def _load_dashboard_module():
    try:
        return importlib.import_module("bayesian_predictor.dashboard")
    except ModuleNotFoundError:
        pytest.fail("The Bayesian CTRV posterior dashboard module is missing.")


@pytest.fixture
def metric_dashboard(request):
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0, 1, 3, 5, 7, 9],
        reference_y=np.zeros(6),
        observed_x=[0, 1, 3, 5, 7, 9],
        observed_y=np.zeros(6),
        reference_time_seconds=[100, 102, 105, 109, 114, 120],
    )
    loads = []

    def load(count):
        loads.append(count)
        positions = {2: [[3, 0], [6, 0]], 3: [[5, 0], [17, 0]], 5: [[9, 0]]}
        forecast = None
        if count in positions:
            means = np.asarray(positions[count], dtype=float)
            draws = means[None] + np.array(
                [[[-0.1, -0.1]], [[-0.1, 0.1]], [[0.1, -0.1]], [[0.1, 0.1]]]
            )
            forecast = dashboard.PosteriorDashboardForecast(
                time_offsets_seconds=np.arange(1, len(means) + 1),
                median_positions=means,
                sample_positions=draws,
                position_observation_noise_samples=np.ones(4),
            )
        return dashboard.PosteriorDashboardUpdate(
            count, _dashboard_samples(), forecast=forecast
        )

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=6,
        prediction_count=2,
        prediction_region_style="none",
        figure=figure,
        **getattr(request, "param", {}),
    )
    try:
        yield figure, navigator, loads
    finally:
        navigator.disconnect()
        plt.close(figure)


def _set_metric_display(
    navigator,
    *,
    follow_metric_time=None,
    metric_window_width=None,
    follow_ship_view_span_m=None,
    **options,
):
    navigator.set_display_options(
        **{
            name: getattr(navigator, name)
            for name in (
                "show_legend",
                "show_reference_trajectory",
                "show_observed_trajectory",
                "show_current_position",
                "show_sample_trajectories",
                "show_median_forecast",
                "show_prediction_region_50",
                "show_prediction_region_90",
            )
        },
        metric_display_options=options,
        **(
            {}
            if follow_metric_time is None
            else {"follow_metric_time": follow_metric_time}
        ),
        **(
            {}
            if metric_window_width is None
            else {"metric_window_width": metric_window_width}
        ),
        **(
            {}
            if follow_ship_view_span_m is None
            else {"follow_ship_view_span_m": follow_ship_view_span_m}
        ),
    )


@pytest.mark.parametrize(
    "metric_dashboard", [{"single_metric_layout": True}], indirect=True
)
def test_stacked_metric_view_selects_one_score_and_seeks_to_its_forecast(
    metric_dashboard,
):
    from matplotlib.backend_bases import MouseEvent

    figure, navigator, loads = metric_dashboard
    navigator.slider.set_val(3)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    metric_axis, other_axis = navigator.metric_axes
    figure.canvas.draw()
    assert not other_axis.get_visible()
    assert not navigator.metric_density_axis.get_visible()
    trajectory = navigator.trajectory_axis.bbox
    assert metric_axis.bbox.y0 > trajectory.y1
    assert metric_axis.bbox.x0 == pytest.approx(trajectory.x0)
    assert metric_axis.bbox.x1 == pytest.approx(trajectory.x1)
    assert metric_axis.get_legend_handles_labels()[1] == ["ADE"]
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(100)
    assert navigator.trajectory_axis.get_title() == ""
    assert navigator.follow_metric_time is False
    np.testing.assert_allclose(metric_axis.get_xlim(), [0, 20])

    _set_metric_display(navigator, show_metric_ade=False, show_metric_rmse=False)
    assert metric_axis.get_legend_handles_labels()[1] == ["FDE"]
    figure.canvas.draw()
    x, y = metric_axis.transData.transform((2, 1))
    event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
    figure.canvas.callbacks.process(event.name, event)
    assert navigator.observation_count == navigator.slider.val == 2
    assert loads == [1, 2, 3]
    _set_metric_display(navigator, follow_ship_view_span_m=300)
    figure.canvas.draw()
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(300)
    assert np.ptp(navigator.trajectory_axis.get_xlim()) / 300 == pytest.approx(
        navigator.trajectory_axis.bbox.width / navigator.trajectory_axis.bbox.height
    )
    figure.set_size_inches(8, 8)
    figure.canvas.draw()
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(300)
    navigator.group_selector.set_active(0)
    figure.canvas.draw()
    assert not metric_axis.get_visible()
    assert np.ptp(navigator.trajectory_axis.get_ylim()) == pytest.approx(300)


def test_metrics_view_uses_two_history_panels_across_the_available_height(
    metric_dashboard,
):
    figure, navigator, _ = metric_dashboard
    navigator.group_selector.set_active(2)
    figure.canvas.draw()
    assert len(navigator.metric_axes) == 2
    assert [axis.get_title() for axis in navigator.metric_axes] == [
        "Point prediction",
        "Probabilistic prediction",
    ]
    assert navigator.metric_axes[0].bbox.y1 == pytest.approx(
        navigator.trajectory_axis.bbox.y1
    )
    assert navigator.metric_axes[1].bbox.y0 == pytest.approx(
        navigator.trajectory_axis.bbox.y0
    )
    assert all(
        axis.bbox.height
        > 1.4 * navigator.posterior_axes_by_group["motion"][0].bbox.height
        for axis in navigator.metric_axes
    )


def test_metrics_history_uses_forecast_origins_and_complete_horizons(metric_dashboard):
    figure, navigator, loads = metric_dashboard
    metrics_updates = []
    navigator._on_metrics_change = metrics_updates.append
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    figure.canvas.draw()
    point_axis, probability_axis = navigator.metric_axes
    curves = {line.get_label(): line for line in point_axis.lines}
    for label, expected in (
        ("ADE", [0.5, 5.0]),
        ("FDE", [1.0, 10.0]),
        ("RMSE", [np.sqrt(0.5), np.sqrt(50)]),
    ):
        line = curves[label]
        finite = np.isfinite(line.get_ydata())
        np.testing.assert_allclose(np.asarray(line.get_xdata())[finite], [2.0, 5.0])
        np.testing.assert_allclose(np.asarray(line.get_ydata())[finite], expected)
    assert point_axis.get_xlim() == pytest.approx(probability_axis.get_xlim())
    assert point_axis.get_xlabel() == "Forecast origin time [s]"
    assert navigator.metric_density_axis.get_visible()
    assert navigator.metric_density_axis.get_ylabel() == "NLPD"
    assert metrics_updates[-1].joint_coverage_50_count == 3
    assert metrics_updates[-1].joint_coverage_90_count == 3
    assert metrics_updates[-1].joint_coverage_total == 5
    assert navigator.group_selector.ax.get_title() == ""
    assert loads == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("energy_enabled", [False, True])
def test_metric_scale_changes_preserve_signed_scores_playback_and_cached_forecasts(
    metric_dashboard, monkeypatch, energy_enabled
):
    dashboard = _load_dashboard_module()
    figure, navigator, loads = metric_dashboard
    navigator.group_selector.set_active(2)
    origins = np.arange(4.0)
    histories = {
        name: np.array([0.0, 0.05, 4.0, 3000.0]) for name in dashboard.METRIC_CURVES
    }
    histories["show_metric_nlpd"] = np.array([-2.0, 0.0, 5.0, 3800.0])
    histories["show_metric_student_t_nlpd"] = np.array([-1.0, 0.0, 4.0, 20.0])
    monkeypatch.setattr(
        navigator,
        "_metric_history",
        lambda: (origins, histories, 2.0, "Forecast origin time [s]"),
    )
    _set_metric_display(navigator, show_metric_energy_score=energy_enabled)
    previous_count, previous_loads = navigator.observation_count, loads.copy()
    navigator._is_playing = True
    for scale in ("symlog", "linear"):
        navigator.set_metric_y_scale(scale)
        figure.canvas.draw()
        assert navigator.is_playing
        assert navigator.observation_count == previous_count and loads == previous_loads
        for axis in (*navigator.metric_axes, navigator.metric_density_axis):
            if not axis.get_visible():
                continue
            assert axis.get_yscale() == scale
            for line in axis.lines:
                if line.get_label().startswith("_"):
                    continue
                assert line.get_marker() in ("None", "", " ")
                assert line.get_linestyle() == "-"
                pixels = axis.transData.transform(line.get_xydata())
                assert np.isfinite(pixels).all()
        nlpd_axis = (
            navigator.metric_density_axis
            if energy_enabled
            else navigator.metric_axes[1]
        )
        assert nlpd_axis.get_ylim()[0] <= -2 and nlpd_axis.get_ylim()[1] >= 3800
        nlpd_line = next(
            line for line in nlpd_axis.lines if line.get_label() == "NLPD (Gaussian)"
        )
        np.testing.assert_array_equal(
            nlpd_line.get_ydata(), histories["show_metric_nlpd"]
        )
        student_line = next(
            line
            for line in nlpd_axis.lines
            if line.get_label() == "NLPD (Student-t, ν=5)"
        )
        np.testing.assert_array_equal(
            student_line.get_ydata(), histories["show_metric_student_t_nlpd"]
        )
        curves = [
            line
            for axis in (*navigator.metric_axes, navigator.metric_density_axis)
            for line in axis.lines
            if not line.get_label().startswith("_")
        ]
        assert (
            len({line.get_color() for line in curves})
            == len(curves)
            == (6 if energy_enabled else 5)
        )
        renderer = figure.canvas.get_renderer()
        for legend_axis in navigator.metric_axes:
            legend_bottom = legend_axis.get_legend().get_window_extent(renderer).y0
            targets = [legend_axis]
            if legend_axis is navigator.metric_axes[1] and energy_enabled:
                targets.append(navigator.metric_density_axis)
            for target in targets:
                for line in target.lines:
                    if not line.get_label().startswith("_"):
                        assert (
                            target.transData.transform(line.get_xydata())[:, 1].max()
                            < legend_bottom - 4
                        )
    with pytest.raises(ValueError, match="linear.*symlog"):
        navigator.set_metric_y_scale("log")
    assert navigator.metric_y_scale == "linear"
    navigator._is_playing = False


@pytest.mark.parametrize("energy_enabled", [False, True])
def test_student_t_nlpd_matches_forecast_covariance_and_uses_nlpd_axis(
    metric_dashboard, energy_enabled
):
    from scipy.stats import multivariate_t

    dashboard = _load_dashboard_module()
    _, navigator, _ = metric_dashboard
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    update = navigator._updates_by_count[2]
    samples = update.forecast.posterior_positions
    means, covariances = dashboard.validation_metrics.latent_position_moments(
        samples[:, :, 0], samples[:, :, 1]
    )
    targets = dashboard._forecast_reference_positions(navigator.trajectory, update)
    expected = np.mean(
        [
            -multivariate_t.logpdf(target, loc=mean, shape=covariance * 3 / 5, df=5)
            for target, mean, covariance in zip(
                targets, means, covariances, strict=True
            )
        ]
    )
    assert navigator._forecast_metrics_by_count[
        2
    ].student_t_negative_log_predictive_density == pytest.approx(expected)
    _set_metric_display(
        navigator,
        show_metric_energy_score=energy_enabled,
        show_metric_nlpd=False,
        show_metric_student_t_nlpd=True,
    )
    navigator.group_selector.set_active(2)
    navigator.figure.canvas.draw()
    axis = navigator.metric_density_axis if energy_enabled else navigator.metric_axes[1]
    assert navigator.metric_density_axis.get_visible() == energy_enabled
    assert axis.get_legend_handles_labels()[1] == ["NLPD (Student-t, ν=5)"]


def test_live_playback_interval_preserves_stage_and_playback(metric_dashboard):
    _, navigator, loads = metric_dashboard
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    navigator.toggle_playback(None)
    navigator.set_playback_interval(200)
    assert navigator._playback_timer.interval == 200
    assert navigator.is_playing
    assert navigator.observation_count == 2
    assert loads == [1, 2]
    navigator.pause_playback()
    navigator.set_playback_interval(1500)
    assert navigator._playback_timer.interval == 1500
    assert not navigator.is_playing
    with pytest.raises(ValueError):
        navigator.set_playback_interval(0)
    assert navigator._playback_timer.interval == 1500


def test_metric_time_window_follows_slider_and_reuses_forecasts(
    metric_dashboard, monkeypatch
):
    dashboard = _load_dashboard_module()
    figure, navigator, loads = metric_dashboard
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)

    def unexpected_scoring(*_args, **_kwargs):
        pytest.fail("Changing the time window scored cached forecasts again")

    monkeypatch.setattr(
        dashboard.validation_metrics, "gaussian_position_metrics", unexpected_scoring
    )
    _set_metric_display(navigator, follow_metric_time=True, metric_window_width=10)
    figure.canvas.draw()
    for axis in (*navigator.metric_axes, navigator.metric_density_axis):
        assert axis.get_xlim() == pytest.approx([5, 15])
    ade = next(
        line for line in navigator.metric_axes[0].lines if line.get_label() == "ADE"
    )
    np.testing.assert_allclose(ade.get_xdata()[np.isfinite(ade.get_ydata())], [5])
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    assert all(
        axis.get_xlim() == pytest.approx([0, 10]) for axis in navigator.metric_axes
    )
    _set_metric_display(navigator, metric_window_width=1)
    assert navigator.metric_axes[0].get_xlim() == pytest.approx([1.1, 2.1])
    assert navigator.metric_axes[0].get_ylim()[1] < 2
    _set_metric_display(navigator, follow_metric_time=False)
    assert all(
        axis.get_xlim() == pytest.approx([0, 20]) for axis in navigator.metric_axes
    )
    assert loads == [1, 2, 3, 4, 5]


def test_first_scored_forecast_is_retained_without_a_point_marker(metric_dashboard):
    _, navigator, _ = metric_dashboard
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    lines = [
        line
        for axis in (*navigator.metric_axes[:2], navigator.metric_density_axis)
        for line in axis.lines
        if not line.get_label().startswith("_")
    ]
    assert len(lines) == 6
    for line in lines:
        assert np.count_nonzero(np.isfinite(line.get_ydata())) == 1
        assert line.get_marker() in (None, "None", "none", "", " ")


def test_metric_redraws_reuse_scores_and_coverage_follows_slider(
    metric_dashboard, monkeypatch
):
    dashboard = _load_dashboard_module()
    figure, navigator, loads = metric_dashboard
    metrics_updates = []
    navigator._on_metrics_change = metrics_updates.append
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)

    def unexpected_scoring(*_args, **_kwargs):
        pytest.fail("Cached forecasts were scored again during a display change")

    monkeypatch.setattr(
        dashboard.validation_metrics, "gaussian_position_metrics", unexpected_scoring
    )
    monkeypatch.setattr(
        dashboard.validation_metrics, "gaussian_position_coverage", unexpected_scoring
    )
    navigator.group_selector.set_active(2)
    _set_metric_display(
        navigator,
        show_metric_rmse=False,
        show_metric_fde=False,
        show_metric_energy_score=False,
    )
    point_axis, probability_axis = navigator.metric_axes
    assert {
        line.get_label()
        for line in point_axis.lines
        if not line.get_label().startswith("_")
    } == {"ADE"}
    assert probability_axis.get_ylabel() == "NLPD"
    assert not navigator.metric_density_axis.get_visible()
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    figure.canvas.draw()
    assert metrics_updates[-1].joint_coverage_50_count == 1
    assert metrics_updates[-1].joint_coverage_90_count == 1
    assert metrics_updates[-1].joint_coverage_total == 2
    cursor = next(
        line for line in point_axis.lines if line.get_label() == "_current_time"
    )
    np.testing.assert_allclose(cursor.get_xdata(), [2, 2])
    assert loads == [1, 2, 3, 4, 5]


def test_nlpd_axis_stays_black_and_moves_left_without_energy_score(metric_dashboard):
    figure, navigator, _ = metric_dashboard
    navigator.slider.set_val(3)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    for energy_enabled in (True, False, True):
        _set_metric_display(navigator, show_metric_energy_score=energy_enabled)
        figure.canvas.draw()
        axis = (
            navigator.metric_density_axis
            if energy_enabled
            else navigator.metric_axes[1]
        )
        assert axis.get_ylabel() == "NLPD"
        assert axis.yaxis.get_label_position() == (
            "right" if energy_enabled else "left"
        )
        assert to_rgba(axis.yaxis.label.get_color()) == (0, 0, 0, 1)
        assert all(
            to_rgba(label.get_color()) == (0, 0, 0, 1)
            for label in axis.get_yticklabels()
        )
        assert navigator.metric_density_axis.get_visible() == energy_enabled


@pytest.mark.parametrize("figure_size", [(9.5, 5.5), (11, 8)])
def test_metric_legend_space_preserves_zoom(metric_dashboard, figure_size):
    figure, navigator, _ = metric_dashboard
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    figure.set_size_inches(*figure_size)
    figure.canvas.draw()
    navigator.metric_axes[0].set_ylim(0, 2)
    figure.canvas.draw()
    assert navigator.metric_axes[0].get_ylim() == pytest.approx([0, 2])
    figure.set_size_inches(12, 8)
    figure.canvas.draw()
    assert navigator.metric_axes[0].get_ylim() == pytest.approx([0, 2])


def test_metrics_view_survives_settings_layout_and_language_changes(metric_dashboard):
    figure, navigator, _ = metric_dashboard
    navigator.set_settings_visible(False)
    figure.canvas.draw()
    assert navigator.group_selector.ax.get_visible()
    navigator.group_selector.set_active(2)
    navigator.set_settings_visible(False)
    navigator.set_language("de")
    figure.canvas.draw()
    assert navigator.metric_axes[0].get_title() == "Punktvorhersage"
    assert all(axis.get_visible() for axis in navigator.metric_axes)
    assert not any(
        axis.get_visible()
        for axes in navigator.posterior_axes_by_group.values()
        for axis in axes
    )
    assert navigator.group_selector.ax.get_visible()
    navigator.group_selector.set_active(0)
    figure.canvas.draw()
    assert not navigator.metric_density_axis.get_visible()
    assert not any(axis.get_visible() for axis in navigator.metric_axes)
    assert all(
        axis.get_visible()
        for axes in navigator.posterior_axes_by_group.values()
        for axis in axes
    )
    navigator.set_settings_visible(True)
    navigator.group_selector.set_active(2)
    navigator.set_language("en")
    assert navigator.metric_axes[0].get_title() == "Point prediction"


def test_metrics_empty_states_before_evaluation(metric_dashboard):
    figure, navigator, _ = metric_dashboard
    navigator.group_selector.set_active(2)
    figure.canvas.draw()
    assert all(
        any(text.get_text() == "No complete evaluated forecasts" for text in axis.texts)
        for axis in navigator.metric_axes
    )
    _set_metric_display(
        navigator,
        **{
            f"show_metric_{name}": False
            for name in (
                "ade",
                "rmse",
                "fde",
                "energy_score",
                "nlpd",
                "student_t_nlpd",
            )
        },
    )
    assert all(
        any(text.get_text() == "No metrics selected" for text in axis.texts)
        for axis in navigator.metric_axes
    )
    assert not navigator.metric_density_axis.get_visible()


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("figure_size", [(9.5, 5.5), (11, 8)])
def test_metric_axes_labels_fit_the_dashboard(
    metric_dashboard, tmp_path, language, figure_size
):
    figure, navigator, _ = metric_dashboard
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    navigator.set_language(language)
    figure.set_size_inches(*figure_size)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    _assert_dashboard_vertical_spacing(navigator, renderer)
    density_bounds = navigator.metric_density_axis.get_tightbbox(renderer)
    assert density_bounds.x1 < figure.bbox.x1
    assert (
        navigator.metric_density_axis.yaxis.label.get_window_extent(renderer).x0
        > navigator.metric_density_axis.bbox.x1
    )
    for axis in navigator.metric_axes:
        assert axis.get_tightbbox(renderer).x0 > navigator.trajectory_axis.bbox.x1
        legend_bounds = axis.get_legend().get_window_extent(renderer)
        assert (
            axis.bbox.x1 - renderer.points_to_pixels(12)
            < legend_bounds.x1
            <= axis.bbox.x1
        )
        assert (
            axis.bbox.y1 - renderer.points_to_pixels(12)
            < legend_bounds.y1
            <= axis.bbox.y1
        )
        data_axes = (
            (axis, navigator.metric_density_axis)
            if axis is navigator.metric_axes[1]
            else (axis,)
        )
        for data_axis in data_axes:
            for line in data_axis.lines:
                if line.get_label().startswith("_"):
                    continue
                visible = line.get_xydata()
                visible = visible[np.isfinite(visible).all(axis=1)]
                if len(visible):
                    assert data_axis.transData.transform(visible)[
                        :, 1
                    ].max() < legend_bounds.y0 - renderer.points_to_pixels(4)
    limits = [
        axis.get_ylim()
        for axis in (*navigator.metric_axes, navigator.metric_density_axis)
    ]
    figure.canvas.draw()
    np.testing.assert_allclose(
        [
            axis.get_ylim()
            for axis in (*navigator.metric_axes, navigator.metric_density_axis)
        ],
        limits,
    )
    if figure_size == (11, 8) and language == "en":
        figure.savefig(tmp_path / "metrics_dashboard.png", dpi=120)


@pytest.mark.parametrize("has_reference", [True, False])
def test_metrics_use_observation_counts_when_timestamps_are_unavailable(
    metric_dashboard, has_reference
):
    figure, navigator, _ = metric_dashboard
    navigator.trajectory = replace(
        navigator.trajectory,
        reference_time_seconds=np.full(6, np.nan),
        has_reference=has_reference,
    )
    navigator.slider.set_val(5)
    navigator.show_selected_observation_count(None)
    navigator.group_selector.set_active(2)
    figure.canvas.draw()
    assert navigator.metric_axes[0].get_xlabel() == "Observation count N"
    _set_metric_display(navigator, follow_metric_time=True, metric_window_width=3)
    assert navigator.metric_axes[0].get_xlim() == pytest.approx([2.3, 5.3])
    if not has_reference:
        assert all(
            any(text.get_text() == "No reference trajectory" for text in axis.texts)
            for axis in navigator.metric_axes
        )


def test_async_metric_coverage_excludes_cached_forecasts_after_the_selected_stage(
    metric_dashboard,
):
    dashboard = _load_dashboard_module()
    _, source, _ = metric_dashboard
    source.slider.set_val(5)
    source.show_selected_observation_count(None)
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    requests = []
    metrics_updates = []
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        source.trajectory,
        source.priors,
        maximum_observation_count=6,
        prediction_count=2,
        prediction_region_style="none",
        figure=figure,
        request_update=requests.append,
        on_metrics_change=metrics_updates.append,
    )
    try:
        navigator.group_selector.set_active(2)
        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)
        for count in (5, 1, 3, 2):
            navigator.accept_update(source._updates_by_count[count])
        assert navigator.observation_count == 3
        assert metrics_updates[-1].joint_coverage_50_count == 2
        assert metrics_updates[-1].joint_coverage_90_count == 2
        assert metrics_updates[-1].joint_coverage_total == 4
        assert all(count == 3 for count in requests)
    finally:
        navigator.disconnect()
        plt.close(figure)


def test_reference_theta_without_omega_uses_yaw_not_position_course():
    dashboard = _load_dashboard_module()
    data = pd.DataFrame(
        {"time": [0.0, 0.5, 2.0], "theta": np.deg2rad([179.0, -179.0, 178.0])}
    )
    heading, rate, derived, minimum = dashboard._reference_heading_and_turn_rate(
        data,
        start_index=0,
        count=3,
        time_seconds=data.time.to_numpy(),
        reference_x=np.array([0.0, 1.0, 2.0]),
        reference_y=np.zeros(3),
    )
    np.testing.assert_allclose(heading, [179.0, -179.0, 178.0])
    assert np.isnan(rate[0])
    np.testing.assert_allclose(rate[1:], [4.0, -2.0])
    assert derived and minimum == 2


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("positions_only", [False, True])
def test_br24_dashboard_displays_reference_yaw_rate_without_using_it_in_filter(
    tmp_path, supplied, positions_only
):
    dashboard = _load_dashboard_module()
    data = pd.DataFrame(
        {
            "time": [10.0, 10.5, 12.0],
            "cycle_counter": [1, 2, 3],
            "sensor_x": [0.0] * 3,
            "sensor_y": [0.0] * 3,
            "sensor_yaw": [0.0] * 3,
            "detection_id": [1] * 3,
            "range": [10.0, 11.0, 12.0],
            "azimuth": [0.0] * 3,
            "std_range": [0.5] * 3,
            "std_azimuth": [0.01] * 3,
            "x_relative": [10.0, 11.0, 12.0],
            "y_relative": [0.0] * 3,
            "ground_truth_x": [10.0, 11.0, 12.0],
            "ground_truth_y": [0.0] * 3,
            "ground_truth_yaw": np.deg2rad([179.0, -179.0, 178.0]),
            "ground_truth_velocity": [2.0] * 3,
        }
    )
    if supplied:
        data["ground_truth_turn_rate"] = [0.1, 0.2, 0.3]
    if positions_only:
        data = data.drop(columns=["ground_truth_yaw", "ground_truth_velocity"])
    path = tmp_path / "radar.csv"
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method="smc",
        inference_seed=42,
        prediction_count=0,
    )

    def prepare():
        data.to_csv(path, index=False)
        return dashboard.create_br24_radar_dashboard_loader(
            path,
            experiment=experiment,
            priors=bayesian_model.BayesianCTRVPriors(),
            smc_config=smc.SequentialMonteCarloCTRVConfig(
                particle_count=64, posterior_draw_count=16
            ),
        )

    trajectory, _, _, load = prepare()
    assert trajectory.reference_turn_rate_is_derived is not supplied
    assert trajectory.reference_speed_is_derived is positions_only
    assert trajectory.reference_heading_is_derived is positions_only
    if positions_only and not supplied:
        assert np.isnan(trajectory.reference_state_at(2)[4])
    else:
        assert trajectory.reference_state_at(2)[4] == pytest.approx(
            np.rad2deg(0.2) if supplied else 4.0
        )
    if not supplied:
        assert np.isnan(trajectory.reference_state_at(1)[4])
    before = load(2)
    data["ground_truth_yaw"] = [0.0, 0.0, 0.0]
    if supplied:
        data["ground_truth_turn_rate"] = [9.0, 9.0, 9.0]
    _, _, _, other_load = prepare()
    after = other_load(2)
    for name in before.samples_by_parameter:
        np.testing.assert_array_equal(
            before.samples_by_parameter[name], after.samples_by_parameter[name]
        )


@pytest.mark.parametrize("method", ["smc", "vi", "mcmc"])
def test_br24_loader_reports_current_observation_log_density_without_reference(
    tmp_path, monkeypatch, method
):
    dashboard = _load_dashboard_module()
    data = pd.DataFrame(
        {
            "time": [10.0, 10.5, 12.0, 13.0, 14.0],
            "cycle_counter": [1, 2, 3, 4, 5],
            "sensor_x": 0.0,
            "sensor_y": 0.0,
            "sensor_yaw": 0.0,
            "detection_id": 1.0,
            "range": 10.0,
            "azimuth": 0.0,
            "std_range": 0.5,
            "std_azimuth": 0.01,
            "x_relative": 10.0,
            "y_relative": 0.0,
        }
    )
    data.loc[
        4,
        [
            "detection_id",
            "range",
            "azimuth",
            "std_range",
            "std_azimuth",
            "x_relative",
            "y_relative",
        ],
    ] = np.nan
    path = tmp_path / "radar.csv"
    data.to_csv(path, index=False)
    spread = np.linspace(-0.01, 0.01, 32)
    fit = _FakeFit(
        {
            "x_at_origin": 10.0 + spread,
            "y_at_origin": spread,
            "speed_at_origin": np.full(32, 1e-6),
            "heading_at_origin": spread,
            "turn_rate_at_origin": spread * 1e-4,
            "sigma_position_observation": np.full(32, 0.1),
            "sigma_speed_process": np.full(32, 1e-6),
            "sigma_turn_rate_process": np.full(32, 1e-6),
        }
    )
    fit.converged = False
    monkeypatch.setattr(
        dashboard.batch_inference, "fit_bayesian_ctrv_model", lambda *a, **k: fit
    )
    trajectory, _, _, load = dashboard.create_br24_radar_dashboard_loader(
        path,
        experiment=dashboard.PosteriorDashboardConfig(
            start_index=0,
            maximum_observation_count=None,
            position_noise_std_m=0.0,
            position_noise_seed=2026,
            inference_method=method,
            inference_seed=42,
            prediction_count=0,
        ),
        priors=bayesian_model.BayesianCTRVPriors(),
        smc_config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=64, posterior_draw_count=32
        ),
    )

    assert not trajectory.has_reference
    assert load(1).predictive_log_density is None
    for count in (2, 3, 4):
        update = load(count)
        assert update.radar_detection_id == 1
        assert np.isfinite(update.predictive_log_density)
        metrics = dashboard.analysis_metrics_at(trajectory, {count: update}, count)
        assert metrics.negative_log_predictive_density is None
    last_score = update.predictive_log_density
    assert load(5).predictive_log_density is None
    assert load(4).predictive_log_density == last_score


class _FakeFit:
    def __init__(self, variables):
        self._variables = variables

    def stan_variable(self, variable_name, **_kwargs):
        return self._variables[variable_name]


@pytest.mark.parametrize("batch", [False, True])
def test_forecast_keeps_sample_origins_paired_with_selected_future_draws(batch):
    dashboard = _load_dashboard_module()
    values = {
        "x_prediction": np.array([[11.0], [22.0], [33.0], [44.0]]),
        "y_prediction": np.array([[1.0], [2.0], [3.0], [4.0]]),
        "sigma_position_observation": np.array([0.2, 0.4, 0.6, 0.8]),
    }
    if batch:
        values.update(
            x_state=np.array([[999, 10], [999, 20], [999, 30], [999, 40]]),
            y_state=np.array([[999, -1], [999, -2], [999, -3], [999, -4]]),
        )
    else:
        values.update(x_at_origin=[10, 20, 30, 40], y_at_origin=[-1, -2, -3, -4])
    forecast = dashboard._extract_dashboard_forecast(_FakeFit(values), [1.0], 2)
    np.testing.assert_array_equal(
        forecast.sample_origin_positions, [[10, -1], [40, -4]]
    )
    np.testing.assert_array_equal(forecast.sample_positions[:, 0], [[11, 1], [44, 4]])
    assert not forecast.sample_origin_positions.flags.writeable


def test_disabling_visible_samples_keeps_full_forecast_draws_and_empty_origins():
    dashboard = _load_dashboard_module()
    forecast = dashboard._extract_dashboard_forecast(
        _FakeFit(
            {
                "x_prediction": [[11.0], [22.0]],
                "y_prediction": [[1.0], [2.0]],
                "x_at_origin": [10.0, 20.0],
                "y_at_origin": [-1.0, -2.0],
            }
        ),
        [1.0],
        0,
    )
    assert forecast.sample_positions.shape == (0, 1, 2)
    assert forecast.sample_origin_positions.shape == (0, 2)
    np.testing.assert_array_equal(
        forecast.posterior_positions[:, 0], [[11, 1], [22, 2]]
    )


@pytest.mark.parametrize("origins", [[[1, 2]], [[1, 2], [3, np.nan]]])
def test_forecast_rejects_unpaired_or_nonfinite_sample_origins(origins):
    dashboard = _load_dashboard_module()
    with pytest.raises(ValueError, match="Sample origins"):
        dashboard.PosteriorDashboardForecast(
            time_offsets_seconds=[1.0],
            median_positions=[[2.0, 3.0]],
            sample_positions=[[[1.0, 2.0]], [[3.0, 4.0]]],
            sample_origin_positions=origins,
        )


def test_smc_forecasts_export_their_paired_latent_origins():
    import bayestraj.models.ctrv as dynamics

    config = smc.SequentialMonteCarloCTRVConfig(
        particle_count=64, posterior_draw_count=12
    )
    tracker = smc.SequentialMonteCarloCTRVFilter.initialize(
        [0.0, 1.0, 2.0],
        [0.0, 2.0, 4.0],
        [0.0, 0.0, 0.0],
        priors=bayesian_model.BayesianCTRVPriors(),
        config=config,
    )
    fit = tracker.forecast([3.5, 5.0], seed=42)
    dx, dy = dynamics.displacements(
        fit.stan_variable("speed_at_origin"),
        fit.stan_variable("heading_at_origin"),
        fit.stan_variable("turn_rate_at_origin"),
        1.5,
    )
    np.testing.assert_allclose(
        fit.stan_variable("x_at_origin") + dx, fit.stan_variable("x_prediction")[:, 0]
    )
    np.testing.assert_allclose(
        fit.stan_variable("y_at_origin") + dy, fit.stan_variable("y_prediction")[:, 0]
    )


@pytest.mark.parametrize("mode", ["m", "km"])
def test_sample_connection_toggle_only_changes_the_drawn_origin(mode):
    dashboard = _load_dashboard_module()
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[1.0],
        median_positions=[[13, 6]],
        sample_positions=[[[12, 5]], [[14, 7]]],
        sample_origin_positions=[[10, 4], [11, 6]],
    )
    calls = []

    def load(count):
        calls.append(count)
        return dashboard.PosteriorDashboardUpdate(
            count, _dashboard_samples(), forecast=forecast
        )

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(3.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=3,
        figure=figure,
        coordinate_display_mode=mode,
        prediction_region_style="none",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        before_calls = list(calls)
        metrics = dashboard.analysis_metrics_at(
            navigator.trajectory, navigator._updates_by_count, 2
        )
        scale = 0.001 if mode == "km" else 1.0

        def paths():
            return [
                line
                for line in navigator.trajectory_axis.lines
                if line.get_color() == "#DC2626" and line.get_alpha() == 0.14
            ]

        for line, expected in zip(
            paths(), ([[10, 4], [12, 5]], [[11, 6], [14, 7]]), strict=True
        ):
            np.testing.assert_allclose(line.get_xydata(), np.array(expected) * scale)
        navigator.set_display_options(
            show_legend=True,
            show_reference_trajectory=True,
            show_observed_trajectory=True,
            show_current_position=True,
            show_sample_trajectories=True,
            show_median_forecast=True,
            show_prediction_region_50=True,
            show_prediction_region_90=True,
            connect_sample_trajectories=True,
        )
        for line, endpoint in zip(paths(), ([12, 5], [14, 7]), strict=True):
            np.testing.assert_allclose(
                line.get_xydata(), np.array([[1, 1], endpoint]) * scale
            )
        assert calls == before_calls
        assert (
            dashboard.analysis_metrics_at(
                navigator.trajectory, navigator._updates_by_count, 2
            )
            == metrics
        )
        np.testing.assert_array_equal(
            forecast.sample_origin_positions, [[10, 4], [11, 6]]
        )
    finally:
        navigator.disconnect()


class _FakeTimer:
    def __init__(self, interval):
        self.interval = interval
        self.callbacks = []
        self.start_count = 0
        self.stop_count = 0

    def add_callback(self, callback, *args, **kwargs):
        self.callbacks.append((callback, args, kwargs))

    def start(self):
        self.start_count += 1

    def stop(self):
        self.stop_count += 1

    def fire(self):
        for callback, args, kwargs in tuple(self.callbacks):
            callback(*args, **kwargs)


def _dashboard_samples(offset=0.0):
    return {
        "current_speed": np.linspace(1.0 + offset, 2.0 + offset, 20),
        "current_heading": np.linspace(-10.0 + offset, 10.0 + offset, 20),
        "current_turn_rate": np.linspace(-1.0 + offset, 1.0 + offset, 20),
        "position_observation_noise": np.linspace(1.0 + offset, 3.0 + offset, 20),
        "speed_process_noise": np.linspace(0.1 + offset, 0.3 + offset, 20),
        "turn_rate_process_noise": np.linspace(0.2 + offset, 0.4 + offset, 20),
    }


@pytest.mark.parametrize("time_origin_seconds", [0.0, 49_078.25])
def test_dashboard_trajectory_reveals_reference_state_when_informative(
    time_origin_seconds,
):
    """The reference sidebar follows the same observability stages as the plots."""
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[10.0, 12.0, 15.0],
        reference_y=[-4.0, -2.0, 1.0],
        observed_x=[99.0, 98.0, 97.0],
        observed_y=[88.0, 87.0, 86.0],
        reference_speed_mps=[5.0, 6.0, 7.0],
        reference_heading_degrees=[20.0, 25.0, 30.0],
        reference_turn_rate_degrees_per_second=[0.5, 0.75, 1.0],
        reference_time_seconds=np.array([0.0, 12.5, 25.0]) + time_origin_seconds,
    )

    prior = trajectory.reference_state_at(0)
    first_position = trajectory.reference_state_at(1)
    second_position = trajectory.reference_state_at(2)
    third_position = trajectory.reference_state_at(3)

    assert np.isnan(prior[:5]).all()
    assert np.isnan(prior[6])
    assert first_position[:2] == pytest.approx((10.0, -4.0))
    assert np.isnan(first_position[2:5]).all()
    assert first_position[6] == pytest.approx(0.0)
    assert second_position[:4] == pytest.approx((12.0, -2.0, 25.0, 6.0))
    assert np.isnan(second_position[4])
    assert second_position[6] == pytest.approx(12.5)
    assert third_position[:5] == pytest.approx((15.0, 1.0, 30.0, 7.0, 1.0))
    assert third_position[5] == "m"
    assert third_position[6] == pytest.approx(25.0)
    np.testing.assert_array_equal(
        trajectory.reference_time_seconds,
        np.array([0.0, 12.5, 25.0]) + time_origin_seconds,
    )


def test_dashboard_analysis_metrics_remain_hidden_until_motion_is_identifiable():
    """A one-position prior forecast does not receive trajectory metrics."""
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 3.0],
        reference_y=[0.0, 0.0, 0.0],
        observed_x=[0.0, 1.0, 3.0],
        observed_y=[0.0, 0.0, 0.0],
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[1.0, 2.0],
        median_positions=[[1.0, 0.0], [4.0, 0.0]],
        sample_positions=np.asarray(
            [
                [[0.9, -0.1], [3.9, -0.1]],
                [[0.9, 0.1], [3.9, 0.1]],
                [[1.1, -0.1], [4.1, -0.1]],
                [[1.1, 0.1], [4.1, 0.1]],
            ]
        ),
    )
    update = dashboard.PosteriorDashboardUpdate(
        1,
        _dashboard_samples(),
        fit_runtime_seconds=0.25,
        forecast=forecast,
    )

    metrics = dashboard.analysis_metrics_at(trajectory, {1: update}, 1)

    assert metrics.ade_m is None
    assert metrics.fde_m is None
    assert metrics.energy_score_m is None
    assert metrics.joint_coverage_50_count == 0
    assert metrics.joint_coverage_90_count == 0
    assert metrics.joint_coverage_total == 0
    assert metrics.fit_runtime_seconds is None


def test_dashboard_title_distinguishes_prior_predictive_updates() -> None:
    dashboard = _load_dashboard_module()
    prior_update = dashboard.PosteriorDashboardUpdate(
        1,
        _dashboard_samples(),
        is_prior_predictive=True,
    )
    posterior_update = dashboard.PosteriorDashboardUpdate(3, _dashboard_samples())

    assert dashboard._posterior_dashboard_title(1, prior_update) == (
        "Bayesian CTRV prior prediction — N = 1"
    )
    assert dashboard._posterior_dashboard_title(3, posterior_update) == (
        "Bayesian CTRV posterior update — N = 3"
    )
    assert dashboard._posterior_dashboard_title(0, None) == (
        "Bayesian CTRV posterior update — N = 0"
    )


def test_dashboard_update_rejects_non_boolean_prior_predictive_flag() -> None:
    dashboard = _load_dashboard_module()

    with pytest.raises(TypeError, match="is_prior_predictive"):
        dashboard.PosteriorDashboardUpdate(
            1,
            _dashboard_samples(),
            is_prior_predictive=1,
        )


@pytest.mark.parametrize("log_density", [-12.5, 1.5, None])
def test_dashboard_analysis_metrics_evaluate_forecast_and_joint_coverage(log_density):
    """Metrics use the current mean forecast and 2D 90% forecast regions."""
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 3.0, 5.0],
        reference_y=[0.0, 0.0, 0.0, 0.0],
        observed_x=[0.0, 1.0, 3.0, 5.0],
        observed_y=[0.0, 0.0, 0.0, 0.0],
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[1.0, 2.0],
        median_positions=[[3.0, 0.0], [6.0, 0.0]],
        sample_positions=np.asarray(
            [
                [[2.9, -0.1], [5.9, -0.1]],
                [[2.9, 0.1], [5.9, 0.1]],
                [[3.1, -0.1], [6.1, -0.1]],
                [[3.1, 0.1], [6.1, 0.1]],
            ]
        ),
        position_observation_noise_samples=np.ones(4),
    )
    update = dashboard.PosteriorDashboardUpdate(
        2,
        _dashboard_samples(),
        predictive_log_density=log_density,
        fit_runtime_seconds=0.25,
        forecast=forecast,
    )
    prior_update = dashboard.PosteriorDashboardUpdate(
        1,
        _dashboard_samples(),
        forecast=forecast,
    )

    metrics = dashboard.analysis_metrics_at(
        trajectory,
        {1: prior_update, 2: update},
        2,
    )

    assert metrics.ade_m == pytest.approx(0.5)
    assert metrics.fde_m == pytest.approx(1.0)
    assert metrics.rmse_m == pytest.approx(np.sqrt(0.5))
    from scipy.stats import rice

    sigma = np.sqrt(1 / 75)
    expected_energy = (
        0.5 * (sigma * np.sqrt(np.pi / 2) + rice.mean(1 / sigma, scale=sigma))
        - sigma * np.sqrt(np.pi) / 2
    )
    assert metrics.energy_score_m == pytest.approx(expected_energy, abs=1e-8)
    expected_nlpd = np.log(2 * np.pi / 75) + 18.75
    assert metrics.negative_log_predictive_density == pytest.approx(expected_nlpd)
    assert metrics.joint_coverage_50_count == 1
    assert metrics.joint_coverage_90_count == 1
    assert metrics.joint_coverage_total == 2
    assert metrics.fit_runtime_seconds == pytest.approx(0.25)


def test_dashboard_metrics_use_full_posterior_draws_not_visible_sample_paths():
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 3.0, 5.0],
        reference_y=[0.0, 0.0, 0.0, 0.0],
        observed_x=[0.0, 1.0, 3.0, 5.0],
        observed_y=[0.0, 0.0, 0.0, 0.0],
    )
    posterior_positions = np.asarray(
        [
            [[2.9, -0.1], [4.9, -0.1]],
            [[2.9, 0.1], [4.9, 0.1]],
            [[3.1, -0.1], [5.1, -0.1]],
            [[3.1, 0.1], [5.1, 0.1]],
        ]
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=np.median(posterior_positions, axis=0),
        sample_positions=np.asarray(
            [
                [[99.0, 99.0], [100.0, 100.0]],
                [[101.0, 101.0], [102.0, 102.0]],
            ]
        ),
        posterior_positions=posterior_positions,
        position_observation_noise_samples=np.ones(4),
    )
    update = dashboard.PosteriorDashboardUpdate(
        2,
        _dashboard_samples(),
        forecast=forecast,
    )

    metrics = dashboard.analysis_metrics_at(trajectory, {2: update}, 2)

    assert metrics.negative_log_predictive_density == pytest.approx(
        np.log(2 * np.pi / 75)
    )

    assert metrics.joint_coverage_50_count == 2
    assert metrics.joint_coverage_90_count == 2
    assert metrics.joint_coverage_total == 2


@pytest.mark.parametrize(
    "noise",
    [
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
        [[1.0], [2.0]],
    ],
)
def test_forecast_rejects_noise_draws_that_are_invalid_or_unpaired(noise):
    dashboard = _load_dashboard_module()

    with pytest.raises(ValueError, match="noise"):
        dashboard.PosteriorDashboardForecast(
            [1.0],
            [[0.0, 0.0]],
            np.zeros((2, 1, 2)),
            position_observation_noise_samples=noise,
        )


def test_forecast_caches_all_paired_noise_draws_independently_of_visible_paths():
    dashboard = _load_dashboard_module()
    noise = np.array([0.2, 0.4, 0.6, 0.8])
    forecast = dashboard._extract_dashboard_forecast(
        _FakeFit(
            {
                "x_prediction": np.zeros((4, 1)),
                "y_prediction": np.zeros((4, 1)),
                "sigma_position_observation": noise,
            }
        ),
        [1.0],
        sample_count=0,
    )
    noise[:] = 99.0

    assert forecast.sample_positions.shape == (0, 1, 2)
    np.testing.assert_array_equal(
        forecast.position_observation_noise_samples, [0.2, 0.4, 0.6, 0.8]
    )
    assert not forecast.position_observation_noise_samples.flags.writeable


@pytest.mark.parametrize("missing", ["reference", "forecast", "future", "draws"])
def test_forecast_nlpd_requires_future_reference_and_paired_forecast_draws(missing):
    dashboard = _load_dashboard_module()
    reference = [0.0, 1.0] if missing == "future" else [0.0, 1.0, 2.0]
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=reference,
        reference_y=np.zeros(len(reference)),
        observed_x=reference,
        observed_y=np.zeros(len(reference)),
        has_reference=missing != "reference",
    )
    forecast = dashboard.PosteriorDashboardForecast(
        [1.0],
        [[2.0, 0.0]],
        np.zeros((0 if missing == "draws" else 2, 1, 2)),
        position_observation_noise_samples=None if missing == "draws" else np.ones(2),
    )
    update = dashboard.PosteriorDashboardUpdate(
        2,
        _dashboard_samples(),
        predictive_log_density=-123.0,
        forecast=None if missing == "forecast" else forecast,
    )

    metrics = dashboard.analysis_metrics_at(trajectory, {2: update}, 2)

    assert metrics.negative_log_predictive_density is None


def _dashboard_fit_variables():
    return {
        "speed_at_origin": np.asarray([2.0, 3.0]),
        "heading_at_origin": np.asarray([0.0, np.pi / 2.0]),
        "turn_rate_at_origin": np.asarray([0.0, np.pi / 180.0]),
        "sigma_position_observation": np.asarray([1.0, 2.0]),
        "sigma_speed_process": np.asarray([0.1, 0.2]),
        "sigma_turn_rate_process": np.asarray([np.pi / 180.0, np.pi / 90.0]),
        "x_prediction": np.asarray([[10.0], [20.0]]),
        "y_prediction": np.asarray([[15.0], [25.0]]),
    }


@pytest.mark.parametrize("method", ["smc", "vi", "mcmc"])
@pytest.mark.parametrize("prediction_count", [0, 1])
def test_processed_loader_times_model_work_without_dashboard_extraction(
    monkeypatch, method, prediction_count
):
    from types import SimpleNamespace

    dashboard = _load_dashboard_module()
    clock = SimpleNamespace(value=0.0)
    fit = _FakeFit(_dashboard_fit_variables())
    monkeypatch.setattr(dashboard, "perf_counter", lambda: clock.value)

    class Filter:
        effective_sample_size = 10.0
        resample_count = 0

        def __init__(self, count):
            self.processed_observation_count = count

        def update(self, *args):
            clock.value += 2.0
            self.processed_observation_count += 1

        def sample_current_posterior(self, **kwargs):
            clock.value += 7.0
            return fit

        def forecast(self, *args, **kwargs):
            clock.value += 3.0
            return fit

    def initialize(times, *args, **kwargs):
        clock.value += 101.0
        return Filter(len(times))

    def batch_fit(*args, **kwargs):
        clock.value += 5.0
        return fit

    original_samples = dashboard._extract_dashboard_samples
    original_forecast = dashboard._extract_dashboard_forecast

    def samples(*args):
        clock.value += 11.0
        return original_samples(*args)

    def forecast(*args):
        clock.value += 13.0
        return original_forecast(*args)

    monkeypatch.setattr(dashboard, "_extract_dashboard_samples", samples)
    monkeypatch.setattr(dashboard, "_extract_dashboard_forecast", forecast)
    monkeypatch.setattr(
        dashboard.batch_inference, "forecast_ctrv_prior_predictive", batch_fit
    )
    _, _, _, load = dashboard.create_posterior_dashboard_loader(
        _dashboard_trajectory_data(6),
        experiment=dashboard.PosteriorDashboardConfig(
            start_index=0,
            maximum_observation_count=None,
            position_noise_std_m=0.0,
            position_noise_seed=2026,
            inference_method=method,
            inference_seed=42,
            prediction_count=prediction_count,
        ),
        priors=bayesian_model.BayesianCTRVPriors(),
        smc_config=inference.create_default_ctrv_smc_config(),
        vi_config=inference.create_default_vi_config(),
        mcmc_config=inference.create_default_mcmc_config(),
        initialize_online_filter=initialize,
        fit_batch_model=batch_fit,
    )
    prior_runtime = (3.0 if method == "smc" else 5.0) * prediction_count
    assert load(1).fit_runtime_seconds == pytest.approx(prior_runtime)
    load(3)
    expected_runtime = 5.0 if method in {"mcmc", "vi"} else 2.0 + 3.0 * prediction_count
    assert load(4).fit_runtime_seconds == pytest.approx(expected_runtime)


def _dashboard_trajectory_data(count=4):
    return pd.DataFrame(
        {
            "time": np.arange(count, dtype=float) * 10.0,
            "x": np.arange(count, dtype=float) * 50.0,
            "y": np.zeros(count),
            "theta": np.linspace(0.0, np.pi / 6.0, count),
            "omega": np.linspace(0.0, np.pi / 180.0, count),
        }
    )


def test_time_interval_selection_uses_elapsed_seconds():
    dashboard = _load_dashboard_module()
    data = pd.DataFrame({"time": [0.0, 0.05, 0.99, 1.0, 1.01, 2.0]})

    selected = dashboard._select_trajectory_rows_at_interval(data, 1.0)

    assert selected.index.tolist() == [0, 3, 5]


def test_time_interval_selection_keeps_original_timestamps_when_disabled():
    dashboard = _load_dashboard_module()
    data = pd.DataFrame({"time": [0.0, 0.05, 0.99, 1.0, 1.01, 2.0]})

    selected = dashboard._select_trajectory_rows_at_interval(data, None)

    assert selected.index.tolist() == [0, 1, 2, 3, 4, 5]


def test_dashboard_preparation_preserves_processed_state_despite_gui_noise():
    """Reference status data stays separate from the optional GUI perturbation."""
    dashboard = _load_dashboard_module()
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=5.0,
        position_noise_seed=2026,
        inference_method="smc",
        inference_seed=42,
    )

    trajectory, _, _ = dashboard._prepare_posterior_dashboard_trajectory(
        _dashboard_trajectory_data(), experiment=experiment, reserve_prediction=0
    )

    np.testing.assert_allclose(
        trajectory.reference_speed_mps, [np.nan, 5.0, 5.0, 5.0], equal_nan=True
    )
    assert trajectory.reference_heading_degrees == pytest.approx(
        [0.0, 10.0, 20.0, 30.0]
    )
    assert trajectory.reference_turn_rate_degrees_per_second == pytest.approx(
        [0.0, 1 / 3, 2 / 3, 1.0]
    )
    assert not np.array_equal(trajectory.reference_x, trajectory.observed_x)


@pytest.mark.parametrize("method", ["smc"])
def test_online_forecast_uses_only_selected_prefix_and_preserves_filter(method):
    dashboard = _load_dashboard_module()
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=method,
        inference_seed=42,
        prediction_count=2,
        prediction_sample_count=5,
    )
    data = _dashboard_trajectory_data(6)
    changed_future = data.copy()
    changed_future.loc[2:, "x"] += 1_000.0
    changed_future.loc[2:, "y"] -= 1_000.0

    def loader(data, config=experiment):
        return dashboard.create_posterior_dashboard_loader(
            data,
            experiment=config,
            priors=bayesian_model.BayesianCTRVPriors(),
            vi_config={},
            mcmc_config={},
            smc_config=smc.SequentialMonteCarloCTRVConfig(
                particle_count=32, posterior_draw_count=30
            ),
        )[-1]

    load = loader(data)
    update = load(2)
    forecast = update.forecast
    assert forecast.time_offsets_seconds == pytest.approx([10, 20])
    assert forecast.median_positions.shape == (2, 2)
    assert forecast.sample_positions.shape == (5, 2, 2)
    assert forecast.posterior_positions.shape == (30, 2, 2)
    assert forecast.median_positions == pytest.approx(
        loader(changed_future)(2).forecast.median_positions
    )
    assert forecast.sample_positions == pytest.approx(load(2).forecast.sample_positions)
    without_forecast = loader(data, replace(experiment, prediction_count=0))
    for count in (2, 3):
        actual, baseline = load(count), without_forecast(count)
        for name in dashboard.PARAMETER_NAMES:
            np.testing.assert_array_equal(
                actual.samples_by_parameter[name], baseline.samples_by_parameter[name]
            )
    assert load(5).forecast.time_offsets_seconds == pytest.approx([10])
    assert load(6).forecast is None


@pytest.mark.parametrize("method", ["vi", "mcmc"])
@pytest.mark.parametrize("supplied_covariance", [False, True])
def test_batch_forecast_extracts_latent_draws_and_limits_horizon(
    method, supplied_covariance
):
    dashboard = _load_dashboard_module()
    calls = []

    class ForecastFit(_FakeFit):
        # Exercise VI's mean=False handling as well as regular MCMC draws.
        def stan_variable(self, name, **options):
            if method == "vi":
                assert options.get("mean") is False
            return super().stan_variable(name, **options)

    def fit_batch(window, **options):
        if supplied_covariance and not calls:
            np.testing.assert_array_equal(
                options["position_observations"].measurement_covariances[:, 0, 0],
                np.arange(1, 11),
            )
        calls.append(
            bayesian_model.build_stan_data(
                window,
                priors=options["priors"],
                position_observations=options["position_observations"],
            )
        )
        count = window.prediction_count
        values = _dashboard_fit_variables()
        values["x_prediction"] = np.tile(np.arange(count), (2, 1)) + [[10], [30]]
        values["y_prediction"] = np.tile(np.arange(count), (2, 1)) + [[20], [40]]
        values["x_observation_prediction"] = np.full((2, count), 9999)
        values["y_observation_prediction"] = np.full((2, count), 9999)
        fit = ForecastFit(values)
        if method == "vi":
            fit.variational_sample = True
        return fit

    experiment = dashboard.PosteriorDashboardConfig(
        start_index=1,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=method,
        inference_seed=42,
        prediction_count=3,
        prediction_sample_count=0,
        batch_observation_count=10,
    )
    data = _dashboard_trajectory_data(15)
    if supplied_covariance:
        data = data.assign(cov_xx=np.arange(15), cov_xy=0.0, cov_yy=2.0)
    trajectory, maximum, _, load = dashboard.create_posterior_dashboard_loader(
        data,
        experiment=experiment,
        priors=bayesian_model.BayesianCTRVPriors(),
        vi_config={},
        mcmc_config={},
        smc_config=None,
        fit_batch_model=fit_batch,
    )
    update = load(10)
    assert update.forecast.time_offsets_seconds == pytest.approx([10, 20, 30])
    np.testing.assert_allclose(
        update.forecast.median_positions, [[20, 30], [21, 31], [22, 32]]
    )
    assert update.forecast.sample_positions.shape == (0, 3, 2)
    assert update.forecast.posterior_positions.shape == (2, 3, 2)
    np.testing.assert_array_equal(
        update.forecast.position_observation_noise_samples, [1.0, 2.0]
    )
    nlpd = dashboard.analysis_metrics_at(
        trajectory, {10: update}, 10
    ).negative_log_predictive_density
    assert nlpd is not None and np.isfinite(nlpd)
    assert calls[0]["time_observed"] == pytest.approx(np.arange(10) * 10)
    assert calls[0]["time_prediction"] == pytest.approx([100, 110, 120])
    assert calls[0]["x_observed"] == pytest.approx(trajectory.observed_x[:10])
    assert maximum == 13
    assert load(maximum).forecast.time_offsets_seconds == pytest.approx([10])


def test_dashboard_forecast_tracks_cached_stage_and_preserves_zoom():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    loads = []

    def load(count):
        loads.append(count)
        forecast = dashboard.PosteriorDashboardForecast(
            time_offsets_seconds=[10, 20],
            median_positions=[[10 * count, 20], [10 * count + 1, 21]],
            sample_positions=[
                [[10 * count - 1, 19], [10 * count, 20]],
                [[10 * count + 1, 19], [10 * count + 1, 21]],
                [[10 * count - 1, 21], [10 * count + 1, 20]],
                [[10 * count + 1, 21], [10 * count, 22]],
            ],
        )
        return dashboard.PosteriorDashboardUpdate(
            count, _dashboard_samples(), forecast=forecast
        )

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        prediction_region_style="ellipses",
        show_median_forecast=True,
        show_mean_forecast=False,
    )
    try:
        navigator.follow_checkbox.set_active(0)
        assert not any(
            "Median" in line.get_label() for line in navigator.trajectory_axis.lines
        )
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        navigator.trajectory_axis.set_xlim(0, 40)
        navigator.trajectory_axis.set_ylim(0, 40)
        figure.canvas.draw()
        limits = (
            navigator.trajectory_axis.get_xlim(),
            navigator.trajectory_axis.get_ylim(),
        )
        region_patches = [
            patch
            for patch in navigator.trajectory_axis.patches
            if patch.get_gid().startswith("posterior-predictive-region-")
        ]
        assert len(region_patches) == 4
        assert {
            patch.get_gid().split("-", maxsplit=4)[3] for patch in region_patches
        } == {"0.5", "0.9"}
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]
        assert "Covariance ellipse (50 %)" in legend_labels
        assert "Covariance ellipse (90 %)" in legend_labels
        assert navigator.trajectory_axis.get_legend()._loc == 1
        for count in (1, 2):
            navigator.slider.set_val(count)
            navigator.show_selected_observation_count(None)
            line = next(
                line
                for line in navigator.trajectory_axis.lines
                if "Forecast (median)" in line.get_label()
            )
            assert line.get_xdata()[-2:] == pytest.approx([10 * count, 10 * count + 1])
            np.testing.assert_allclose(
                (
                    navigator.trajectory_axis.get_xlim(),
                    navigator.trajectory_axis.get_ylim(),
                ),
                limits,
            )
        assert loads == [1, 2]
        navigator.slider.set_val(0)
        navigator.show_selected_observation_count(None)
        assert not any(
            "Median" in line.get_label() for line in navigator.trajectory_axis.lines
        )
        assert not navigator.trajectory_axis.patches
    finally:
        navigator.disconnect()


def test_dashboard_regions_are_centered_on_the_full_posterior_median():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    posterior_positions = np.asarray(
        [
            [[9.0, 19.0], [14.0, 24.0]],
            [[9.0, 21.0], [14.0, 26.0]],
            [[11.0, 19.0], [16.0, 24.0]],
            [[11.0, 21.0], [16.0, 26.0]],
        ]
    )
    median_positions = np.median(posterior_positions, axis=0)
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=median_positions,
        sample_positions=np.asarray(
            [
                [[29.0, 39.0], [34.0, 44.0]],
                [[31.0, 41.0], [36.0, 46.0]],
            ]
        ),
        posterior_positions=posterior_positions,
    )

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            forecast=forecast,
        ),
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        prediction_region_style="ellipses",
    )

    try:
        navigator.slider.set_val(1)
        navigator.show_selected_observation_count(None)

        region_patches = [
            patch
            for patch in navigator.trajectory_axis.patches
            if patch.get_gid().startswith("posterior-predictive-region-0.9")
        ]
        assert len(region_patches) == 2
        for time_index, patch in enumerate(region_patches):
            assert patch.center == pytest.approx(median_positions[time_index])
    finally:
        navigator.disconnect()


def test_dashboard_display_options_hide_selected_trajectory_elements():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)

    def load(count):
        forecast = dashboard.PosteriorDashboardForecast(
            time_offsets_seconds=[10, 20],
            median_positions=[[10 * count, 20], [10 * count + 1, 21]],
            sample_positions=[
                [[10 * count - 1, 19], [10 * count, 20]],
                [[10 * count + 1, 19], [10 * count + 1, 21]],
                [[10 * count - 1, 21], [10 * count + 1, 20]],
                [[10 * count + 1, 21], [10 * count, 22]],
            ],
        )
        return dashboard.PosteriorDashboardUpdate(
            count, _dashboard_samples(), forecast=forecast
        )

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        show_reference_trajectory=False,
        show_observed_trajectory=False,
        show_current_position=False,
        show_sample_trajectories=False,
        show_median_forecast=False,
        show_mean_forecast=False,
        show_prediction_region_50=False,
        show_prediction_region_90=True,
        prediction_region_style="ellipses",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        labels = [line.get_label() for line in navigator.trajectory_axis.lines]
        assert labels == []
        region_patches = [
            patch
            for patch in navigator.trajectory_axis.patches
            if patch.get_gid().startswith("posterior-predictive-region-")
        ]
        assert len(region_patches) == 2
        assert all("-0.9-" in patch.get_gid() for patch in region_patches)
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]
        assert legend_labels == ["Covariance ellipse (90 %)"]
    finally:
        navigator.disconnect()


@pytest.mark.parametrize(
    "style",
    [
        "ellipses",
        "density_contours",
        "density_regions",
        "horizon_density_contours",
        "funnel",
    ],
)
def test_dashboard_can_toggle_99_percent_region_without_changing_forecasts(
    metric_dashboard, style
):
    dashboard = _load_dashboard_module()
    _, navigator, loads = metric_dashboard
    navigator.slider.set_val(2)
    navigator.show_selected_observation_count(None)
    forecast = navigator._updates_by_count[2].forecast
    before = dashboard.analysis_metrics_at(
        navigator.trajectory, navigator._updates_by_count, 2
    )
    options = {
        name: getattr(navigator, name)
        for name in (
            "show_legend",
            "show_reference_trajectory",
            "show_observed_trajectory",
            "show_current_position",
            "show_sample_trajectories",
            "show_median_forecast",
            "show_prediction_region_50",
            "show_prediction_region_90",
        )
    }
    for enabled in (True, False):
        navigator.set_display_options(
            **options, prediction_region_style=style, show_prediction_region_99=enabled
        )
        labels = navigator.trajectory_axis.get_legend_handles_labels()[1]
        legend = navigator.trajectory_axis.get_legend()
        labels += [text.get_text() for text in legend.get_texts()]
        assert any("(99 %)" in label for label in labels) == enabled
        assert navigator._updates_by_count[2].forecast is forecast
        assert (
            dashboard.analysis_metrics_at(
                navigator.trajectory, navigator._updates_by_count, 2
            )
            == before
        )
    assert loads == [1, 2]


def test_dashboard_draws_density_contours_instead_of_covariance_ellipses():
    dashboard = _load_dashboard_module()
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    posterior_positions = np.stack(
        (
            np.column_stack((10.0 + np.cos(angles), 20.0 + 0.5 * np.sin(angles))),
            np.column_stack((14.0 + 1.5 * np.cos(angles), 23.0 + np.sin(angles))),
        ),
        axis=1,
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=[[10.0, 20.0], [14.0, 23.0]],
        sample_positions=posterior_positions[:4],
        posterior_positions=posterior_positions,
    )
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            forecast=forecast,
        ),
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        show_sample_trajectories=False,
        prediction_region_style="density_contours",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)

        contour_sets = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-density-contour-"
            )
        ]
        ellipse_regions = [
            patch
            for patch in navigator.trajectory_axis.patches
            if (patch.get_gid() or "").startswith("posterior-predictive-region-")
        ]
        assert len(contour_sets) == 2
        assert ellipse_regions == []
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]
        assert "Per-step density contour (50 %)" in legend_labels
        assert "Per-step density contour (90 %)" in legend_labels
    finally:
        navigator.disconnect()


def test_dashboard_factory_defaults_to_prediction_funnel():
    dashboard = _load_dashboard_module()
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
        ),
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        assert navigator.prediction_region_style == "funnel"
    finally:
        navigator.disconnect()


def test_dashboard_draws_filled_density_regions_without_funnel_patches():
    """Use the two-dimensional particle density rather than a projected funnel."""
    dashboard = _load_dashboard_module()
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    posterior_positions = np.stack(
        (
            np.column_stack((10.0 + np.cos(angles), 20.0 + 0.5 * np.sin(angles))),
            np.column_stack((14.0 + 1.5 * np.cos(angles), 23.0 + np.sin(angles))),
        ),
        axis=1,
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=[[10.0, 20.0], [14.0, 23.0]],
        sample_positions=posterior_positions[:4],
        posterior_positions=posterior_positions,
    )
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            forecast=forecast,
        ),
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        show_sample_trajectories=False,
        prediction_region_style="density_regions",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)

        density_regions = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-density-region-"
            )
        ]
        assert len(density_regions) == 4
        assert not any(
            (patch.get_gid() or "").startswith("posterior-predictive-region-")
            for patch in navigator.trajectory_axis.patches
        )
        assert not any(
            (patch.get_gid() or "").startswith("posterior-predictive-funnel-")
            for patch in navigator.trajectory_axis.patches
        )
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]
        assert "Per-step density region (50 %)" in legend_labels
        assert "Per-step density region (90 %)" in legend_labels
    finally:
        navigator.disconnect()


def test_dashboard_draws_horizon_aggregated_prediction_funnel():
    """Render one density summary across all forecast horizons."""
    dashboard = _load_dashboard_module()
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    posterior_positions = np.stack(
        (
            np.column_stack((10.0 + np.cos(angles), 20.0 + 0.5 * np.sin(angles))),
            np.column_stack((14.0 + 1.5 * np.cos(angles), 23.0 + np.sin(angles))),
        ),
        axis=1,
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=[[10.0, 20.0], [14.0, 23.0]],
        sample_positions=posterior_positions[:4],
        posterior_positions=posterior_positions,
    )
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            forecast=forecast,
        ),
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        show_sample_trajectories=False,
        prediction_region_style="funnel",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)

        horizon_regions = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-horizon-density-region-"
            )
        ]
        per_time_regions = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-density-region-"
            )
        ]
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]

        assert len(horizon_regions) == 2
        assert per_time_regions == []
        assert "Horizon density region (50 %)" in legend_labels
        assert "Horizon density region (90 %)" in legend_labels
    finally:
        navigator.disconnect()


def test_dashboard_draws_horizon_aggregated_density_contours():
    """Render one pair of density contours across all forecast horizons."""
    dashboard = _load_dashboard_module()
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    posterior_positions = np.stack(
        (
            np.column_stack((10.0 + np.cos(angles), 20.0 + 0.5 * np.sin(angles))),
            np.column_stack((14.0 + 1.5 * np.cos(angles), 23.0 + np.sin(angles))),
        ),
        axis=1,
    )
    forecast = dashboard.PosteriorDashboardForecast(
        time_offsets_seconds=[10.0, 20.0],
        median_positions=[[10.0, 20.0], [14.0, 23.0]],
        sample_positions=posterior_positions[:4],
        posterior_positions=posterior_positions,
    )
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([np.arange(4.0)] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            forecast=forecast,
        ),
        maximum_observation_count=4,
        figure=figure,
        prediction_count=2,
        show_sample_trajectories=False,
        prediction_region_style="horizon_density_contours",
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)

        horizon_contours = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-horizon-density-contour"
            )
        ]
        per_time_contours = [
            collection
            for collection in navigator.trajectory_axis.collections
            if (collection.get_gid() or "").startswith(
                "posterior-predictive-density-contour-"
            )
        ]
        legend_labels = [
            text.get_text()
            for text in navigator.trajectory_axis.get_legend().get_texts()
        ]

        assert len(horizon_contours) == 1
        assert per_time_contours == []
        assert "Horizon density contour (50 %)" in legend_labels
        assert "Horizon density contour (90 %)" in legend_labels
    finally:
        navigator.disconnect()


def test_dashboard_display_options_redraw_without_loading_an_update():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    calls = []

    def load(count):
        calls.append(count)
        return dashboard.PosteriorDashboardUpdate(count, _dashboard_samples())

    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        load,
        maximum_observation_count=4,
        figure=figure,
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        assert calls[-1] == 2
        loaded_calls = list(calls)
        navigator.set_display_options(
            show_legend=False,
            show_reference_trajectory=False,
            show_observed_trajectory=True,
            show_current_position=True,
            show_sample_trajectories=True,
            show_median_forecast=True,
            show_prediction_region_50=True,
            show_prediction_region_90=True,
            follow_ship_view_span_m=250.0,
        )
        assert calls == loaded_calls
        assert navigator.follow_ship_view_span_m == pytest.approx(250.0)
        assert not navigator.trajectory_axis.get_legend()
        assert not any(
            line.get_label() == "Reference trajectory"
            for line in navigator.trajectory_axis.lines
        )
    finally:
        navigator.disconnect()


@pytest.mark.parametrize(
    "field,value",
    [
        ("prediction_count", -1),
        ("prediction_count", True),
        ("prediction_sample_count", 1.5),
    ],
)
def test_dashboard_config_rejects_invalid_forecast_settings(field, value):
    dashboard = _load_dashboard_module()
    with pytest.raises(ValueError, match=field):
        dashboard.PosteriorDashboardConfig(
            start_index=0,
            maximum_observation_count=None,
            position_noise_std_m=0.0,
            position_noise_seed=2026,
            inference_method="smc",
            inference_seed=42,
            **{field: value},
        )


def test_async_forecast_waits_for_selected_stage_and_clears_at_route_end():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(4.0)
    figure = Figure(figsize=(11, 8))
    FigureCanvasAgg(figure)
    _, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        maximum_observation_count=4,
        figure=figure,
        request_update=lambda _: None,
        prediction_count=2,
    )

    def mean_lines():
        return [
            line
            for line in navigator.trajectory_axis.lines
            if "Forecast (mean)" in line.get_label()
        ]

    try:
        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)
        for count in (1, 2, 3):
            forecast = dashboard.PosteriorDashboardForecast(
                [10],
                [[count * 10, 20]],
                [[[count * 10, 20]]],
            )
            navigator.accept_update(
                dashboard.PosteriorDashboardUpdate(
                    count, _dashboard_samples(), forecast=forecast
                )
            )
            if count < 3:
                assert navigator.observation_count == 0
                assert not mean_lines()
        assert mean_lines()[0].get_xdata()[-1] == 30
        navigator.slider.set_val(4)
        navigator.show_selected_observation_count(None)
        assert mean_lines()[0].get_xdata()[-1] == 30
        navigator.accept_update(
            dashboard.PosteriorDashboardUpdate(4, _dashboard_samples())
        )
        assert not mean_lines()
        assert any(
            "End of recorded trajectory: no further forecast times." in text.get_text()
            for text in navigator.trajectory_axis.texts
        )
    finally:
        navigator.disconnect()


@pytest.mark.parametrize("inference_method", ["vi", "mcmc", "smc"])
def test_dashboard_config_accepts_all_ctrv_inference_methods(inference_method):
    dashboard = _load_dashboard_module()

    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=20,
        position_noise_std_m=5.0,
        position_noise_seed=2026,
        inference_method=inference_method.upper(),
        inference_seed=42,
    )

    assert experiment.inference_method == inference_method


@pytest.mark.parametrize("inference_method", ["smc"])
def test_dashboard_loader_uses_selected_online_filter_config(inference_method):
    dashboard = _load_dashboard_module()
    smc_config = smc.SequentialMonteCarloCTRVConfig(
        particle_count=48,
        posterior_draw_count=24,
    )
    expected_config = smc_config

    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=inference_method,
        inference_seed=42,
    )

    trajectory, maximum_count, minimum_count, load_update = (
        dashboard.create_posterior_dashboard_loader(
            _dashboard_trajectory_data(),
            experiment=experiment,
            priors=bayesian_model.BayesianCTRVPriors(),
            vi_config=inference.create_default_vi_config(),
            mcmc_config=inference.create_default_mcmc_config(),
            smc_config=smc_config,
        )
    )

    update = load_update(2)

    assert maximum_count == 4
    assert minimum_count == 1
    assert trajectory.reference_x.shape == (4,)
    assert update.observation_count == 2
    assert update.particle_count == expected_config.particle_count
    assert all(
        samples.size == expected_config.posterior_draw_count
        for samples in update.samples_by_parameter.values()
    )


@pytest.mark.parametrize("method", ["vi", "mcmc"])
@pytest.mark.parametrize("window_size", [2, 5, 10, 20])
def test_dashboard_loader_runs_batch_from_prior_then_uses_growing_and_sliding_windows(
    monkeypatch,
    method,
    window_size,
):
    dashboard = _load_dashboard_module()
    vi_config = inference.create_default_vi_config()
    mcmc_config = inference.create_default_mcmc_config()
    fit_calls = []
    prior_calls = []

    def fit_batch_model(window, **options):
        fit_calls.append((window, options))
        return _FakeFit(_dashboard_fit_variables())

    def forecast_prior_predictive(**options):
        prior_calls.append(options)
        draw_count = options["draw_count"]
        prediction_count = len(options["future_time_seconds"])
        values = np.ones(draw_count)
        positions = np.zeros((draw_count, prediction_count))
        return particle_utils.SequentialCTRVFit(
            {
                **{name: values for name in bayesian_model.PARAMETER_NAMES},
                "x_prediction": positions,
                "y_prediction": positions,
                "x_observation_prediction": positions,
                "y_observation_prediction": positions,
            }
        )

    monkeypatch.setattr(
        dashboard.batch_inference,
        "forecast_ctrv_prior_predictive",
        forecast_prior_predictive,
    )
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=method,
        inference_seed=42,
        prediction_count=1,
        batch_observation_count=window_size,
    )
    trajectory, maximum_count, minimum_count, load_update = (
        dashboard.create_posterior_dashboard_loader(
            _dashboard_trajectory_data(15),
            experiment=experiment,
            priors=bayesian_model.BayesianCTRVPriors(),
            vi_config=vi_config,
            mcmc_config=mcmc_config,
            smc_config=inference.create_default_ctrv_smc_config(),
            fit_batch_model=fit_batch_model,
        )
    )

    prior_updates = [load_update(1)]
    fitted_updates = [load_update(count) for count in (2, 3, 9, 10, 11)]

    assert maximum_count == 14
    assert minimum_count == 1
    assert trajectory.reference_x.shape == (15,)
    assert len(prior_calls) == 1
    draw_count = (
        vi_config["draws"]
        if method == "vi"
        else mcmc_config["chains"] * mcmc_config["iter_sampling"]
    )
    assert [call["draw_count"] for call in prior_calls] == [draw_count]
    assert [call["seed"] for call in prior_calls] == [42]
    assert all(update.is_prior_predictive for update in prior_updates)
    assert not any(update.is_prior_predictive for update in fitted_updates)
    expected_counts = [min(count, window_size) for count in (2, 3, 9, 10, 11)]
    assert [call[0].observation_count for call in fit_calls] == expected_counts
    assert [call[0].timestamps[0] for call in fit_calls] == [
        pd.Timestamp("1970-01-01T00:00:00Z"),
        pd.Timestamp("1970-01-01T00:00:00Z"),
        pd.Timestamp("1970-01-01T00:00:00Z"),
        pd.Timestamp("1970-01-01T00:00:00Z"),
        pd.Timestamp("1970-01-01T00:00:00Z"),
    ]
    assert [call[0].timestamps[-2] for call in fit_calls] == [
        pd.Timestamp((count - 1) * 10, unit="s", tz="UTC") for count in expected_counts
    ]
    for (window, options), count in zip(fit_calls, (2, 3, 9, 10, 11), strict=True):
        start = count - window.observation_count
        np.testing.assert_array_equal(
            options["position_observations"].x_meters,
            trajectory.observed_x[start:count],
        )


@pytest.mark.parametrize("method", ["vi", "mcmc", "smc"])
@pytest.mark.parametrize("window_size", [2, 5])
@pytest.mark.parametrize("associated", [False, True])
def test_br24_dashboard_forwards_window_size_only_to_batch_methods(
    monkeypatch, method, window_size, associated
):
    from types import SimpleNamespace

    from bayestraj.observations.br24 import (
        BR24AssociatedMeasurement,
        BR24Detection,
        BR24RadarCycle,
    )

    dashboard = _load_dashboard_module()
    cycles = tuple(
        BR24RadarCycle(
            time_seconds=10.0 + index,
            cycle_counter=index + 1,
            sensor_position=np.zeros(2),
            sensor_yaw_rad=0.0,
            detections=(BR24Detection(1, 10.0, 0.0, 0.5, 0.01),) if index == 0 else (),
        )
        for index in range(3)
    )
    captured = {}
    measurements = tuple(
        BR24AssociatedMeasurement(
            cycle.time_seconds,
            cycle.cycle_counter,
            17,
            np.array([10.0, 0.0]),
            np.array([[2.0, 0.3], [0.3, 1.0]]),
        )
        for cycle in cycles
    )

    def initialize(cycle, **options):
        assert cycle is cycles[0]
        captured.update(options)
        return SimpleNamespace(estimated_position=np.array([10.0, 0.0]))

    def initialize_position(time_seconds, position, covariance, **options):
        assert time_seconds == measurements[0].time_seconds
        np.testing.assert_array_equal(position, measurements[0].position)
        np.testing.assert_array_equal(
            covariance, measurements[0].measurement_covariance
        )
        captured.update(options)
        return SimpleNamespace(estimated_position=position)

    monkeypatch.setattr(dashboard, "read_br24_tracking_input", lambda _: cycles)
    monkeypatch.setattr(dashboard, "read_br24_associated_input", lambda _: measurements)
    monkeypatch.setattr(dashboard, "is_br24_associated_input", lambda _: associated)
    monkeypatch.setattr(dashboard, "is_br24_tracking_input", lambda _: not associated)
    monkeypatch.setattr(dashboard, "read_br24_tracking_reference", lambda _: None)
    monkeypatch.setattr(dashboard.BR24BayesianRadarTracker, "initialize", initialize)
    monkeypatch.setattr(
        dashboard.BR24BayesianRadarTracker, "initialize_position", initialize_position
    )
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=method,
        inference_seed=42,
        batch_observation_count=window_size,
    )
    dashboard.create_br24_radar_dashboard_loader(
        "unused.csv",
        experiment=experiment,
        priors=bayesian_model.BayesianCTRVPriors(),
        smc_config=inference.create_default_ctrv_smc_config(),
    )
    assert captured["observation_count"] == (
        window_size if method in {"vi", "mcmc"} else 7
    )
    assert captured["inference_method"] == method


def test_dashboard_loader_runs_mcmc_seven_observation_sliding_fit_by_default():
    dashboard = _load_dashboard_module()
    vi_config = inference.create_default_vi_config()
    mcmc_config = inference.create_default_mcmc_config()
    fit_calls = []

    def fit_batch_model(window, **options):
        fit_calls.append((window, options))
        return _FakeFit(_dashboard_fit_variables())

    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=None,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method="mcmc",
        inference_seed=42,
        prediction_count=1,
        observation_interval_seconds=10.0,
    )
    trajectory_data = _dashboard_trajectory_data(27)
    trajectory_data["time"] = np.arange(27, dtype=float) * 5.0

    trajectory, maximum_count, minimum_count, load_update = (
        dashboard.create_posterior_dashboard_loader(
            trajectory_data,
            experiment=experiment,
            priors=bayesian_model.BayesianCTRVPriors(),
            vi_config=vi_config,
            mcmc_config=mcmc_config,
            smc_config=inference.create_default_ctrv_smc_config(),
            fit_batch_model=fit_batch_model,
        )
    )

    update = load_update(12)

    assert maximum_count == 13
    assert minimum_count == 1
    assert trajectory.reference_x.shape == (14,)
    assert len(fit_calls) == 1
    window, options = fit_calls[0]
    assert window.observation_count == 7
    assert window.timestamps[0] == pd.Timestamp("1970-01-01T00:00:00Z")
    assert window.timestamps[6] == pd.Timestamp("1970-01-01T00:01:00Z")
    assert options["inference_method"] == "mcmc"
    assert options["seed"] == 42
    assert options["priors"] == bayesian_model.BayesianCTRVPriors()
    assert options["position_observations"].x_meters == pytest.approx(
        trajectory.observed_x[5:12]
    )
    assert options["position_observations"].time_seconds == pytest.approx(
        np.arange(7) * 10.0
    )
    selected_options = {
        name: value
        for name, value in options.items()
        if name
        not in {
            "inference_method",
            "position_observations",
            "priors",
            "seed",
        }
    }
    assert selected_options == mcmc_config
    assert update.observation_count == 12
    assert update.effective_sample_size is None
    assert update.particle_count is None
    assert update.resample_count is None


def test_dashboard_loader_evaluates_mcmc_fit_at_two_on_a_short_trajectory():
    dashboard = _load_dashboard_module()
    fit_counts = []

    def fit_batch_model(window, **options):
        fit_counts.append(window.observation_count)
        return _FakeFit(_dashboard_fit_variables())

    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=3,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method="mcmc",
        inference_seed=42,
        prediction_count=1,
    )

    trajectory, _, minimum_count, load_update = (
        dashboard.create_posterior_dashboard_loader(
            _dashboard_trajectory_data(4),
            experiment=experiment,
            priors=bayesian_model.BayesianCTRVPriors(),
            vi_config=inference.create_default_vi_config(),
            mcmc_config=inference.create_default_mcmc_config(),
            smc_config=inference.create_default_ctrv_smc_config(),
            fit_batch_model=fit_batch_model,
        )
    )

    update = load_update(2)
    metrics = dashboard.analysis_metrics_at(trajectory, {2: update}, 2)

    assert minimum_count == 1
    assert fit_counts == [2]
    assert not update.is_prior_predictive
    assert update.forecast is not None
    assert metrics.ade_m is not None
    assert metrics.fde_m is not None
    assert metrics.rmse_m is not None
    assert metrics.joint_coverage_total == 1


def test_dashboard_loader_updates_one_filter_and_extracts_all_parameters():
    dashboard = _load_dashboard_module()
    trajectory_data = _dashboard_trajectory_data()
    variables = _dashboard_fit_variables()
    initializations = []
    updated_times = []
    posterior_seeds = []

    class FakeFilter:
        def __init__(self, config):
            self.config = config
            self.processed_observation_count = 1
            self.resample_count = 1
            self.effective_sample_size = 24.0

        def update(self, time_seconds, _x_observed, _y_observed):
            updated_times.append(time_seconds)
            self.processed_observation_count += 1

        def sample_current_posterior(self, *, seed):
            posterior_seeds.append(seed)
            return _FakeFit(variables)

    smc_config = smc.SequentialMonteCarloCTRVConfig(
        particle_count=32,
        posterior_draw_count=2,
    )

    def initialize_filter(
        time_seconds,
        x_observed,
        y_observed,
        *,
        priors,
        config,
        seed,
    ):
        initializations.append(
            (time_seconds.copy(), x_observed.copy(), y_observed.copy(), priors, seed)
        )
        return FakeFilter(config)

    trajectory, maximum_count, load_update = (
        dashboard.create_smc_posterior_dashboard_loader(
            trajectory_data,
            start_index=0,
            position_noise_std_m=0.0,
            position_noise_seed=2026,
            priors=bayesian_model.BayesianCTRVPriors(),
            smc_config=smc_config,
            smc_seed=42,
            initialize_filter=initialize_filter,
        )
    )

    updates = tuple(load_update(count) for count in (1, 2, 3))

    assert maximum_count == 4
    assert len(initializations) == 1
    assert initializations[0][0] == pytest.approx([0.0])
    assert updated_times == pytest.approx([10.0, 20.0])
    assert posterior_seeds == [42, 42, 42]
    assert trajectory.reference_x.shape == (4,)
    assert trajectory.reference_y.shape == (4,)
    assert trajectory.observed_x == pytest.approx(trajectory.reference_x)
    assert trajectory.observed_y == pytest.approx(trajectory.reference_y)

    final_update = updates[-1]
    assert final_update.observation_count == 3
    assert tuple(final_update.samples_by_parameter) == dashboard.PARAMETER_NAMES
    assert final_update.samples_by_parameter["current_speed"] == pytest.approx(
        [2.0, 3.0]
    )
    assert final_update.samples_by_parameter["current_heading"] == pytest.approx(
        [0.0, 90.0]
    )
    assert final_update.samples_by_parameter["current_turn_rate"] == pytest.approx(
        [0.0, 1.0]
    )
    assert final_update.samples_by_parameter[
        "turn_rate_process_noise"
    ] == pytest.approx([1.0, 2.0])
    assert final_update.effective_sample_size == pytest.approx(24.0)
    assert final_update.particle_count == 32
    assert final_update.resample_count == 1


def test_dashboard_synchronizes_route_and_three_switchable_posterior_axes():
    dashboard = _load_dashboard_module()
    priors = bayesian_model.BayesianCTRVPriors()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0, 3.0],
        reference_y=[0.0, 1.0, 1.5, 1.8],
        observed_x=[0.1, 1.1, 2.1, 3.1],
        observed_y=[-0.1, 0.9, 1.4, 1.7],
    )
    loaded_counts = []

    def load_update(observation_count):
        loaded_counts.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(offset=0.01 * observation_count),
            effective_sample_size=18.0,
            particle_count=32,
            resample_count=1,
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        priors,
        load_update,
        maximum_observation_count=4,
    )

    try:
        assert navigator.observation_count == 0
        assert navigator.parameter_group == "motion"
        assert navigator.parameter_names == (
            "current_speed",
            "current_heading",
            "current_turn_rate",
        )
        assert [line.get_label() for line in navigator.trajectory_axis.lines] == [
            "Reference trajectory"
        ]
        assert all(
            [line.get_label() for line in axis.lines] == ["Initial prior"]
            for axis in navigator.posterior_axes
        )

        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)

        assert navigator.observation_count == 3
        assert loaded_counts == [1, 2, 3]
        assert [line.get_label() for line in navigator.trajectory_axis.lines] == [
            "Reference trajectory",
            "Observations through N",
            "Current position",
        ]
        observed_line = navigator.trajectory_axis.lines[1]
        assert observed_line.get_xdata() == pytest.approx([0.1, 1.1, 2.1])
        assert observed_line.get_ydata() == pytest.approx([-0.1, 0.9, 1.4])
        assert all(
            [line.get_label() for line in axis.lines]
            == ["Initial prior", "Posterior density"]
            for axis in navigator.posterior_axes
        )

        navigator.group_selector.set_active(1)

        assert navigator.parameter_group == "noise"
        assert navigator.parameter_names == (
            "position_observation_noise",
            "speed_process_noise",
            "turn_rate_process_noise",
        )
        assert loaded_counts == [1, 2, 3]
        assert all(
            [line.get_label() for line in axis.lines]
            == ["Initial prior", "Posterior density"]
            for axis in navigator.posterior_axes
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize("coordinate_mode", ["m", "km"])
@pytest.mark.parametrize("initial_points", [None, True])
def test_reference_points_toggle_redraws_cached_trajectory(
    coordinate_mode, initial_points
):
    dashboard = _load_dashboard_module()
    coordinates = np.array([0.0, 10.0, 20.0])
    trajectory = dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4))
    loaded = []

    def load_update(count):
        loaded.append(count)
        return dashboard.PosteriorDashboardUpdate(count, _dashboard_samples())

    options = (
        {} if initial_points is None else {"show_reference_points": initial_points}
    )
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=3,
        coordinate_display_mode=coordinate_mode,
        **options,
    )
    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        cached_calls = list(loaded)

        def reference_line():
            return next(
                line
                for line in navigator.trajectory_axis.lines
                if line.get_label() == "Reference trajectory"
            )

        assert reference_line().get_marker() == ("o" if initial_points else "None")
        for enabled in (True, False):
            navigator.set_display_options(
                show_legend=True,
                show_reference_trajectory=True,
                show_reference_points=enabled,
                show_observed_trajectory=True,
                show_current_position=True,
                show_sample_trajectories=True,
                show_median_forecast=True,
                show_prediction_region_50=True,
                show_prediction_region_90=True,
            )
            line = reference_line()
            assert line.get_marker() == ("o" if enabled else "None")
            assert line.get_linestyle() == "--"
            scale = 0.001 if coordinate_mode == "km" else 1.0
            np.testing.assert_allclose(line.get_xdata(), coordinates * scale)
            np.testing.assert_allclose(line.get_ydata(), coordinates * scale)
            assert loaded == cached_calls
        np.testing.assert_array_equal(trajectory.reference_x, coordinates)
    finally:
        plt.close(figure)


def test_dashboard_uses_consistent_observation_label_for_raw_and_filtered_positions():
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 10.0],
        reference_y=[0.0, 20.0],
        observed_x=[0.1, 10.1],
        observed_y=[0.2, 20.2],
    )

    def load_update(count):
        return dashboard.PosteriorDashboardUpdate(
            count,
            _dashboard_samples(),
            tracked_positions=[[100.0, 200.0], [101.0, 202.0]] if count == 2 else None,
            radar_tracking_active=True,
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=2,
    )
    try:
        for count, label, expected_x, expected_y in (
            (1, "Observations through N", [0.1], [0.2]),
            (2, "Observations through N", [100.0, 101.0], [200.0, 202.0]),
            (1, "Observations through N", [0.1], [0.2]),
        ):
            navigator.slider.set_val(count)
            navigator.show_selected_observation_count(None)

            line = navigator.trajectory_axis.lines[1]
            assert line.get_label() == label
            assert line.get_xdata() == pytest.approx(expected_x)
            assert line.get_ydata() == pytest.approx(expected_y)
            assert label in navigator.trajectory_axis.get_legend_handles_labels()[1]
    finally:
        navigator.disconnect()
        plt.close(figure)


def test_dashboard_keeps_narrow_uncertainty_posteriors_visible_at_late_stage():
    dashboard = _load_dashboard_module()
    coordinates = np.arange(181.0)

    def load_update(observation_count):
        samples = _dashboard_samples()
        samples.update(
            {
                "position_observation_noise": np.linspace(
                    8.19727683, 8.19729686, 1_000
                ),
                "speed_process_noise": np.linspace(0.08197693, 0.08197859, 1_000),
                "turn_rate_process_noise": np.linspace(0.53273733, 0.53274843, 1_000),
            }
        )
        return dashboard.PosteriorDashboardUpdate(observation_count, samples)

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        dashboard.PosteriorDashboardTrajectory(*([coordinates] * 4)),
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=181,
    )

    try:
        navigator.slider.set_val(181)
        navigator.show_selected_observation_count(None)
        navigator.group_selector.set_active(1)

        for axis in navigator.posterior_axes:
            posterior_line = next(
                line for line in axis.lines if line.get_label() == "Posterior density"
            )
            posterior_density = np.asarray(posterior_line.get_ydata(), dtype=float)
            assert np.all(np.isfinite(posterior_density))
            assert np.max(posterior_density) > 0.0
    finally:
        plt.close(figure)


def test_dashboard_shows_batch_prior_until_minimum_observation_count():
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0, 3.0],
        reference_y=[0.0, 1.0, 1.5, 1.8],
        observed_x=[0.0, 1.0, 2.0, 3.0],
        observed_y=[0.0, 1.0, 1.5, 1.8],
    )
    loaded_counts = []

    def load_update(observation_count):
        loaded_counts.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=4,
        minimum_posterior_observation_count=3,
    )

    try:
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)

        assert navigator.observation_count == 2
        assert loaded_counts == []
        assert all(
            [line.get_label() for line in axis.lines] == ["Initial prior"]
            for axis in navigator.posterior_axes
        )
        assert all(
            "Posterior available from N = 3" in {text.get_text() for text in axis.texts}
            for axis in navigator.posterior_axes
        )

        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)

        assert loaded_counts == [3]
        assert all(
            [line.get_label() for line in axis.lines]
            == ["Initial prior", "Posterior density"]
            for axis in navigator.posterior_axes
        )
    finally:
        plt.close(figure)


def test_dashboard_arrow_keys_reuse_cached_stages_and_respect_boundaries():
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0],
        reference_y=[0.0, 1.0],
        observed_x=[0.0, 1.0],
        observed_y=[0.0, 1.0],
    )
    loaded_counts = []

    def load_update(observation_count):
        loaded_counts.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=2,
    )

    def press(key):
        event = KeyEvent("key_press_event", figure.canvas, key=key)
        figure.canvas.callbacks.process("key_press_event", event)

    try:
        press("left")
        press("right")
        press("right")
        press("right")
        press("left")

        assert navigator.observation_count == 1
        assert navigator.slider.val == pytest.approx(1.0)
        assert loaded_counts == [1, 2]
    finally:
        plt.close(figure)


def test_dashboard_runner_uses_configured_inference_loader(monkeypatch):
    dashboard = _load_dashboard_module()
    trajectory_data = _dashboard_trajectory_data()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0, 3.0],
        reference_y=[0.0, 1.0, 1.5, 1.8],
        observed_x=[0.0, 1.0, 2.0, 3.0],
        observed_y=[0.0, 1.0, 1.5, 1.8],
    )
    experiment = dashboard.PosteriorDashboardConfig(
        start_index=0,
        maximum_observation_count=3,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method="vi",
        inference_seed=42,
    )
    priors = bayesian_model.BayesianCTRVPriors()
    vi_config = inference.create_default_vi_config()
    mcmc_config = inference.create_default_mcmc_config()
    smc_config = inference.create_default_ctrv_smc_config()
    loader_calls = []
    figure_calls = []

    monkeypatch.setattr(
        dashboard.observations_io,
        "read_position_trajectory",
        lambda _data_file: trajectory_data,
    )

    def create_loader(data, **options):
        loader_calls.append((data, options))
        return trajectory, 3, 3, lambda _count: None

    def create_figure(
        selected_trajectory,
        selected_priors,
        update_loader,
        **options,
    ):
        figure_calls.append(
            (selected_trajectory, selected_priors, update_loader, options)
        )
        return plt.figure(), object()

    monkeypatch.setattr(dashboard, "create_posterior_dashboard_loader", create_loader)
    monkeypatch.setattr(
        dashboard,
        "create_sequential_posterior_dashboard_figure",
        create_figure,
    )

    figure, navigator = dashboard.run_bayesian_ctrv_posterior_dashboard(
        data_file=Path("trajectory.csv"),
        experiment=experiment,
        priors=priors,
        vi_config=vi_config,
        mcmc_config=mcmc_config,
        smc_config=smc_config,
        playback_interval_ms=750,
        show_legend=False,
        show=False,
    )

    assert len(loader_calls) == 1
    _, loader_options = loader_calls[0]
    assert loader_options == {
        "experiment": experiment,
        "priors": priors,
        "vi_config": vi_config,
        "mcmc_config": mcmc_config,
        "smc_config": smc_config,
    }
    assert len(figure_calls) == 1
    assert figure_calls[0][3] == {
        "maximum_observation_count": 3,
        "minimum_posterior_observation_count": 3,
        "show_legend": False,
        "playback_interval_ms": 750,
        "prediction_count": experiment.prediction_count,
        "coordinate_display_mode": "m",
    }
    assert navigator is not None
    assert not plt.fignum_exists(figure.number)


def test_dashboard_keeps_manual_trajectory_zoom_without_aspect_limit_warning(
    caplog,
):
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0, 3.0],
        reference_y=[0.0, 1.0, 1.5, 1.8],
        observed_x=[0.0, 1.0, 2.0, 3.0],
        observed_y=[0.0, 1.0, 1.5, 1.8],
    )

    def load_update(observation_count):
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=4,
    )

    try:
        navigator.follow_checkbox.set_active(0)
        navigator.slider.set_val(2)
        navigator.show_selected_observation_count(None)
        navigator.trajectory_axis.set_xlim(0.5, 2.5)
        navigator.trajectory_axis.set_ylim(0.4, 1.6)
        figure.canvas.draw()
        zoomed_xlim = navigator.trajectory_axis.get_xlim()
        zoomed_ylim = navigator.trajectory_axis.get_ylim()

        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)
        figure.canvas.draw()

        assert navigator.trajectory_axis.get_xlim() == pytest.approx(zoomed_xlim)
        assert navigator.trajectory_axis.get_ylim() == pytest.approx(zoomed_ylim)
        assert "Ignoring fixed" not in caplog.text
    finally:
        plt.close(figure)


def test_dashboard_playback_advances_stops_and_restarts(monkeypatch):
    dashboard = _load_dashboard_module()
    fake_timer = _FakeTimer(interval=750)
    monkeypatch.setattr(
        FigureCanvasBase,
        "new_timer",
        lambda _canvas, *, interval, callbacks=None: fake_timer,
    )
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0],
        reference_y=[0.0, 1.0],
        observed_x=[0.0, 1.0],
        observed_y=[0.0, 1.0],
    )
    loaded_counts = []

    def load_update(observation_count):
        loaded_counts.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=2,
        playback_interval_ms=750,
    )

    try:
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Start"
        assert fake_timer.interval == 750

        navigator.toggle_playback(None)
        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 1

        fake_timer.fire()
        assert navigator.observation_count == 1
        assert loaded_counts == [1]
        assert navigator.is_playing is True

        fake_timer.fire()
        assert navigator.observation_count == 2
        assert loaded_counts == [1, 2]
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Restart"
        assert fake_timer.stop_count == 1

        navigator.toggle_playback(None)
        assert navigator.observation_count == 0
        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 2

        navigator.toggle_playback(None)
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Start"
        assert fake_timer.stop_count == 2
    finally:
        plt.close(figure)


@pytest.mark.parametrize("space_key", [" ", "space"])
def test_dashboard_space_key_toggles_and_restarts_playback(monkeypatch, space_key):
    dashboard = _load_dashboard_module()
    fake_timer = _FakeTimer(interval=1_000)
    monkeypatch.setattr(
        FigureCanvasBase,
        "new_timer",
        lambda _canvas, *, interval, callbacks=None: fake_timer,
    )
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0],
        reference_y=[0.0, 1.0],
        observed_x=[0.0, 1.0],
        observed_y=[0.0, 1.0],
    )

    def load_update(observation_count):
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=1,
    )

    def press_space():
        event = KeyEvent("key_press_event", figure.canvas, key=space_key)
        figure.canvas.callbacks.process("key_press_event", event)

    try:
        press_space()
        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 1

        fake_timer.fire()
        assert navigator.observation_count == 1
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Restart"

        press_space()
        assert navigator.observation_count == 0
        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 2

        press_space()
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Start"
        assert fake_timer.stop_count == 2
    finally:
        plt.close(figure)


def test_manual_dashboard_navigation_pauses_playback(monkeypatch):
    dashboard = _load_dashboard_module()
    fake_timer = _FakeTimer(interval=1_000)
    monkeypatch.setattr(
        FigureCanvasBase,
        "new_timer",
        lambda _canvas, *, interval, callbacks=None: fake_timer,
    )
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0],
        reference_y=[0.0, 1.0, 1.5],
        observed_x=[0.0, 1.0, 2.0],
        observed_y=[0.0, 1.0, 1.5],
    )
    loaded_counts = []

    def load_update(observation_count):
        loaded_counts.append(observation_count)
        return dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        )

    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        load_update,
        maximum_observation_count=3,
    )

    try:
        navigator.toggle_playback(None)
        event = KeyEvent("key_press_event", figure.canvas, key="right")
        figure.canvas.callbacks.process("key_press_event", event)

        assert navigator.observation_count == 1
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Start"
        assert fake_timer.stop_count == 1

        navigator.toggle_playback(None)
        navigator.slider.set_val(3)
        navigator.show_selected_observation_count(None)

        assert navigator.observation_count == 3
        assert navigator.is_playing is False
        assert navigator.playback_button.label.get_text() == "Restart"
        assert fake_timer.stop_count == 2
        assert loaded_counts == [1, 2, 3]
    finally:
        plt.close(figure)


def test_dragging_dashboard_slider_resumes_running_playback(monkeypatch):
    dashboard = _load_dashboard_module()
    fake_timer = _FakeTimer(interval=1_000)
    monkeypatch.setattr(
        FigureCanvasBase,
        "new_timer",
        lambda _canvas, *, interval, callbacks=None: fake_timer,
    )
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0, 2.0, 3.0],
        reference_y=[0.0, 1.0, 2.0, 3.0],
        observed_x=[0.0, 1.0, 2.0, 3.0],
        observed_y=[0.0, 1.0, 2.0, 3.0],
    )
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        lambda count: dashboard.PosteriorDashboardUpdate(count, _dashboard_samples()),
        maximum_observation_count=3,
    )

    try:
        navigator.toggle_playback(None)
        x, y = navigator.slider.ax.transAxes.transform((0.5, 0.5))
        press = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
        release = MouseEvent("button_release_event", figure.canvas, x, y, button=1)

        figure.canvas.callbacks.process("button_press_event", press)
        assert fake_timer.stop_count == 1
        navigator.slider.set_val(2)
        figure.canvas.callbacks.process("button_release_event", release)

        assert navigator.observation_count == 2
        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 2
        fake_timer.fire()
        assert navigator.observation_count == 3
        assert navigator.is_playing is False

        figure.canvas.callbacks.process("button_press_event", press)
        navigator.slider.set_val(1)
        figure.canvas.callbacks.process("button_release_event", release)
        assert navigator.observation_count == 1
        assert navigator.is_playing is False
        assert fake_timer.start_count == 2
    finally:
        plt.close(figure)


@pytest.mark.parametrize("playback_interval_ms", [True, 1.5, 0, -1])
def test_dashboard_rejects_invalid_playback_intervals(playback_interval_ms):
    dashboard = _load_dashboard_module()
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0],
        reference_y=[0.0, 1.0],
        observed_x=[0.0, 1.0],
        observed_y=[0.0, 1.0],
    )

    with pytest.raises(
        ValueError,
        match="playback_interval_ms must be a positive integer",
    ):
        dashboard.create_sequential_posterior_dashboard_figure(
            trajectory,
            bayesian_model.BayesianCTRVPriors(),
            lambda _count: None,
            maximum_observation_count=2,
            playback_interval_ms=playback_interval_ms,
        )


def test_playback_button_click_is_not_handled_as_slider_release(monkeypatch):
    dashboard = _load_dashboard_module()
    fake_timer = _FakeTimer(interval=1_000)
    monkeypatch.setattr(
        FigureCanvasBase,
        "new_timer",
        lambda _canvas, *, interval, callbacks=None: fake_timer,
    )
    trajectory = dashboard.PosteriorDashboardTrajectory(
        reference_x=[0.0, 1.0],
        reference_y=[0.0, 1.0],
        observed_x=[0.0, 1.0],
        observed_y=[0.0, 1.0],
    )
    figure, navigator = dashboard.create_sequential_posterior_dashboard_figure(
        trajectory,
        bayesian_model.BayesianCTRVPriors(),
        lambda observation_count: dashboard.PosteriorDashboardUpdate(
            observation_count,
            _dashboard_samples(),
        ),
        maximum_observation_count=2,
    )

    try:
        x_position, y_position = navigator.playback_button.ax.transAxes.transform(
            (0.5, 0.5)
        )
        press = MouseEvent(
            "button_press_event",
            figure.canvas,
            x_position,
            y_position,
            button=1,
        )
        release = MouseEvent(
            "button_release_event",
            figure.canvas,
            x_position,
            y_position,
            button=1,
        )
        figure.canvas.callbacks.process("button_press_event", press)
        figure.canvas.callbacks.process("button_release_event", release)

        assert navigator.is_playing is True
        assert navigator.playback_button.label.get_text() == "Pause"
        assert fake_timer.start_count == 1
        assert fake_timer.stop_count == 0
    finally:
        plt.close(figure)
