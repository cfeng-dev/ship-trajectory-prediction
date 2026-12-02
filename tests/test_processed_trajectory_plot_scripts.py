"""Tests for trajectory plotting and evaluation entrypoints."""

import runpy
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from imm_predictor import player as imm_player

from bayestraj.inference.ctrv_smc import SequentialMonteCarloCTRVConfig
from bayestraj.validation import bayesian_ctrv_workflow as bayesian_workflow
from bayestraj.validation import imm_workflow, rolling, runtime_plotting
from bayestraj.validation import plotting as validation_plotting

PROJECT_ROOT = Path(__file__).parents[1]


def test_rolling_plot_uses_exact_forecast_positions_without_shifting_regions(
    monkeypatch,
):
    monkeypatch.setattr(plt, "show", lambda: None)
    arguments = dict(
        forecast_origin_x=100.0,
        forecast_origin_y=200.0,
        x_samples=np.array([[8, 12], [10, 15], [9, 16], [11, 17]]),
        y_samples=np.array([[0, 1], [1, 4], [3, 2], [2, 6]]),
        forecast_time_seconds=np.array([0, 1, 2]),
    )
    figures = []
    axes = []
    try:
        for overrides in ({}, {"forecast_positions": [[2, 0], [0, 5]]}):
            group = validation_plotting.RollingPosteriorPlotData(
                **arguments, **overrides
            )
            figure, axis = validation_plotting.plot_bayesian_rolling_predictions(
                [100, 2, 4],
                [200, 3, 5],
                [group],
                initial_observation_count=1,
                inference_mode="online",
                sample_trajectories_per_forecast=0,
                forecast_label="Forecast",
            )
            figures.append(figure)
            axes.append(axis)
        lines = [
            next(line for line in axis.lines if line.get_label() == "Forecast")
            for axis in axes
        ]
        np.testing.assert_array_equal(lines[0].get_xdata(), [100, 9.5, 15])
        np.testing.assert_array_equal(lines[0].get_ydata(), [200, 1.5, 3.25])
        np.testing.assert_array_equal(lines[1].get_xdata(), [100, 2, 0])
        np.testing.assert_array_equal(lines[1].get_ydata(), [200, 0, 5])
        assert len(axes[0].patches) == len(axes[1].patches) > 0
        for original, overridden in zip(axes[0].patches, axes[1].patches, strict=True):
            np.testing.assert_array_equal(
                original.get_path().vertices, overridden.get_path().vertices
            )
            np.testing.assert_array_equal(
                original.get_patch_transform().get_matrix(),
                overridden.get_patch_transform().get_matrix(),
            )
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.fixture
def imm_median_case():
    # A 75% point mass pins each marginal median, despite the distant second mode.
    mixtures = tuple(
        imm_player.IMMStateMixture(
            [0.75, 0.25, 0.0],
            tuple(
                imm_player.IMMStatePosterior([x, y, 0, 0, 1], np.zeros((5, 5)))
                for x, y in positions
            ),
        )
        for positions in (
            [(2, 0), (34, 12), (99, 99)],
            [(0, 5), (16, 45), (99, 99)],
        )
    )
    return SimpleNamespace(
        module=runpy.run_path(PROJECT_ROOT / "scripts/model_evaluation/imm.py"),
        workflow=imm_workflow,
        forecast=SimpleNamespace(
            time_seconds=np.array([1.0, 2.0]),
            position_means=np.array([[10.0, 3.0], [4.0, 15.0]]),
            position_covariances=np.tile(4 * np.eye(2), (2, 1, 1)),
            mode_probabilities=np.tile([0.75, 0.25, 0.0], (2, 1)),
        ),
        reference=SimpleNamespace(
            x_meters=np.array([999.0, 2.0, 4.0]),
            y_meters=np.array([999.0, 3.0, 5.0]),
        ),
        mixtures=mixtures,
    )


def _score_imm_case(case, medians):
    return case.workflow._evaluate_forecast(
        case.forecast,
        credible_interval=0.9,
        forecast_median_positions=medians,
        reference=case.reference,
        specification=rolling.build_online_forecast_specs(
            3, initial_observation_count=1, prediction_count=2, stride=1
        )[0],
        forecast_origin_time=0.0,
        forecast_origin_position=[100.0, 200.0],
        forecast_runtime_seconds=0.01,
    )


def test_imm_evaluation_uses_mean_errors_and_keeps_true_median_columns(
    imm_median_case,
):
    case = imm_median_case
    tracker = SimpleNamespace(forecast_mixtures=lambda times: case.mixtures)
    medians = imm_player._forecast_position_medians(tracker, case.forecast)
    np.testing.assert_array_equal(medians, [[2, 0], [0, 5]])
    table, covariances = _score_imm_case(case, medians)
    mean_table, _ = _score_imm_case(case, case.forecast.position_means)

    np.testing.assert_array_equal(table[["x_median", "y_median"]], medians)
    np.testing.assert_array_equal(table[["x_median_route", "y_median_route"]], medians)
    np.testing.assert_array_equal(
        table[["x_mean", "y_mean"]], case.forecast.position_means
    )
    assert table["point_estimate"].eq("mean").all()
    np.testing.assert_array_equal(table["position_error_m"], [8, 10])
    np.testing.assert_array_equal(mean_table["position_error_m"], [8, 10])
    np.testing.assert_array_equal(covariances, case.forecast.position_covariances)
    changed_columns = {
        "x_median",
        "y_median",
        "x_median_route",
        "y_median_route",
    }
    unchanged = [name for name in table.columns if name not in changed_columns]
    pd.testing.assert_frame_equal(table[unchanged], mean_table[unchanged])
    summary = case.workflow._summarize_predictions(table)
    assert summary.ade_m == 9.0
    assert summary.fde_m == 10.0
    _, diagnostics = runtime_plotting._rolling_window_metric_series(table)
    assert diagnostics["rmse_m"] == pytest.approx([np.sqrt(82.0)])

    # GUI, evaluation CSV and comparison must use the same point forecast.
    stage = SimpleNamespace(
        observation_count=1,
        forecast=case.forecast,
        forecast_median_positions=medians,
    )
    gui = imm_player._forecast_metrics(stage, case.reference, coverage_stages=(stage,))
    assert gui.ade_m == summary.ade_m
    assert gui.fde_m == summary.fde_m
    assert gui.rmse_m == pytest.approx(diagnostics["rmse_m"][0])
    from bayestraj.validation import comparison

    validated = comparison._validate_table(table, "imm")
    np.testing.assert_array_equal(validated["position_error_m"], [8, 10])


@pytest.mark.parametrize("medians", [[[1, 2]], [[1, 2], [np.nan, 3]]])
def test_imm_evaluation_rejects_invalid_median_positions(imm_median_case, medians):
    with pytest.raises(ValueError, match="finite|aligned|median"):
        _score_imm_case(imm_median_case, medians)


def test_imm_evaluation_exports_predictor_medians_without_trajectory_plots(
    imm_median_case, tmp_path, monkeypatch
):
    case = imm_median_case
    namespace = case.module["main"].__globals__
    source = tmp_path / "radar.csv"
    pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "cycle_counter": [1, 2, 3],
            "sensor_x": 0.0,
            "sensor_y": 0.0,
            "sensor_yaw": 0.0,
            "detection_id": 1,
            "range": [10.0, 11.0, 12.0],
            "azimuth": 0.0,
            "std_range": 0.5,
            "std_azimuth": 0.0,
            "x_relative": [10.0, 11.0, 12.0],
            "y_relative": 0.0,
            "ground_truth_x": case.reference.x_meters,
            "ground_truth_y": case.reference.y_meters,
            "ground_truth_yaw": 0.0,
            "ground_truth_velocity": 1.0,
        }
    ).to_csv(source, index=False)

    class Tracker:
        estimated_position = np.array([100.0, 200.0])
        last_observation_time_seconds = 0.0

        @classmethod
        def initialize(cls, cycle, *, initial_detection_id):
            return cls()

        def forecast(self, times, *, seed):
            assert seed == 42
            np.testing.assert_array_equal(times, [1, 2])
            return case.forecast

        def forecast_mixtures(self, times):
            np.testing.assert_array_equal(times, [1, 2])
            return case.mixtures

    output = tmp_path / "imm.csv"
    monkeypatch.setattr(
        case.workflow, "_load_optional_imm_tracker", lambda path: Tracker
    )
    monkeypatch.setitem(namespace, "DATA_FILE", source)
    monkeypatch.setitem(namespace, "OUTPUT_DIR", output.parent)
    monkeypatch.setitem(namespace, "SHOW_ROLLING_DIAGNOSTICS_PLOT", False)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    arguments = ["--observations", "1", "--predictions", "2", "--stride", "2"]
    try:
        table, summary = case.module["main"](arguments)
        assert summary.ade_m == 9.0
        assert summary.fde_m == 10.0
        np.testing.assert_array_equal(table["position_error_m"], [8, 10])
        exported = pd.read_csv(output)
        np.testing.assert_array_equal(
            exported[["x_median", "y_median"]], [[2, 0], [0, 5]]
        )
        assert shown == []
    finally:
        for figure in shown:
            plt.close(figure)


def test_imm_evaluation_loader_matches_predictor_medians_without_changing_filter():
    if not imm_player.IMM_PYTHON.is_file():
        pytest.skip("Optional local IMM implementation is unavailable")
    backend = runpy.run_path(str(imm_player.IMM_PYTHON))
    module = runpy.run_path(PROJECT_ROOT / "scripts/model_evaluation/imm.py")
    state = backend["_IMMState"](
        cv_state=np.array([10.0, 3.0, 20.0, 4.0]),
        cv_covariance=np.zeros((4, 4)),
        ctrv_state=np.array([10.0, 20.0, np.arctan2(4, 3), 0.2, 5.0]),
        ctrv_covariance=np.zeros((5, 5)),
        ca_state=np.array([10.0, 3.0, 0.0, 20.0, 4.0, 0.0]),
        ca_covariance=np.zeros((6, 6)),
        mode_probabilities=np.array([0.75, 0.2, 0.05]),
    )
    arguments = dict(
        _last_observation_time_seconds=0.0,
        _sensor_position=np.array([100.0, -50.0]),
    )
    original = backend["BR24IMMTracker"](_state=deepcopy(state), **arguments)
    evaluator = imm_workflow._load_optional_imm_tracker(module["IMM_PYTHON"])(
        _state=deepcopy(state), **arguments
    )
    predictor = imm_player._load_optional_imm_tracker()(
        _state=deepcopy(state), **arguments
    )
    times = [0.4, 2.7]
    expected_forecast = original.forecast(times)
    forecast = evaluator.forecast(times)
    expected_medians = imm_player._forecast_position_medians(
        predictor, predictor.forecast(times)
    )
    actual_medians = imm_player._forecast_position_medians(evaluator, forecast)
    assert np.max(np.abs(expected_medians - expected_forecast.position_means)) > 0.01
    np.testing.assert_array_equal(actual_medians, expected_medians)
    for name in ("position_means", "position_covariances", "mode_probabilities"):
        np.testing.assert_array_equal(
            getattr(forecast, name), getattr(expected_forecast, name)
        )
        np.testing.assert_array_equal(
            getattr(evaluator.forecast(times), name), getattr(expected_forecast, name)
        )
    np.testing.assert_array_equal(
        evaluator.estimated_position, original.estimated_position
    )


def test_imm_run_button_exports_the_same_early_forecast_origins_as_bayesian(
    tmp_path, monkeypatch
):
    module = runpy.run_path(PROJECT_ROOT / "scripts/model_evaluation/imm.py")
    settings = module["main"].__globals__
    if not settings["IMM_PYTHON"].is_file() or not settings["DATA_FILE"].is_file():
        pytest.skip("Optional local IMM implementation or BR24 data is unavailable")
    output = tmp_path / "imm.csv"
    monkeypatch.setitem(settings, "OUTPUT_DIR", output.parent)
    monkeypatch.setitem(settings, "SHOW_ROLLING_DIAGNOSTICS_PLOT", False)
    monkeypatch.setitem(settings, "MAX_WINDOWS", 2)
    try:
        cycles = (
            imm_workflow.br24.read_br24_tracking_input(settings["DATA_FILE"])
            if imm_workflow.br24.is_br24_tracking_input(settings["DATA_FILE"])
            else imm_workflow.br24.read_br24_associated_input(settings["DATA_FILE"])
        )
    except PermissionError:
        pytest.skip("Optional local IMM/BR24 input is not readable")
    bayesian = runpy.run_path(
        PROJECT_ROOT / "scripts/model_evaluation/bayesian_ctrv.py"
    )
    experiment = bayesian["EXPERIMENT"]
    windows = bayesian_workflow._build_evaluation_windows(
        len(cycles),
        online_mode=True,
        batch_observation_count=experiment.observation_count,
        prediction_count=experiment.prediction_count,
        stride=experiment.stride,
        window_mode=None,
    )[:2]

    predictions, summary = module["main"]([])

    expected_origins = [
        window.forecast_start_index
        for window in windows
        for _ in range(window.prediction_count)
    ]
    expected_targets = [
        index
        for window in windows
        for index in range(
            window.forecast_start_index,
            window.forecast_start_index + window.prediction_count,
        )
    ]
    assert summary.window_count == 2
    assert predictions["forecast_start_index"].tolist() == expected_origins
    assert predictions["target_index"].tolist() == expected_targets
    assert predictions["observation_count"].tolist() == expected_origins
    assert predictions["forecast_origin_seconds"].iloc[0] == cycles[1].time_seconds
    assert predictions["time"].iloc[0] == pd.Timestamp(
        cycles[2].time_seconds, unit="s", tz="UTC"
    )
    assert np.all(np.isfinite(predictions["negative_log_predictive_density"]))
    exported = pd.read_csv(output)
    assert exported["forecast_start_index"].tolist() == expected_origins
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize(
    ("arguments", "diagnostics_enabled", "expected_plots"),
    [
        ([], True, 6),
        (["--stride", "2"], True, 6),
        (["--no-plot"], True, 0),
        ([], False, 0),
    ],
)
def test_imm_evaluation_entrypoint_adds_metric_plots_without_changing_export(
    tmp_path, monkeypatch, arguments, diagnostics_enabled, expected_plots
):
    module = runpy.run_path(PROJECT_ROOT / "scripts/model_evaluation/imm.py")
    predictions = pd.DataFrame(
        {
            "window_index": [0, 0, 1, 1],
            "forecast_origin_seconds": [100.0, 100.0, 102.5, 102.5],
            "horizon_step": [1, 2, 1, 2],
            "position_error_m": [3.0, 4.0, 5.0, 12.0],
            "negative_log_predictive_density": [1.0, 3.0, 5.0, 7.0],
            "energy_score_m": [2.0, 4.0, 6.0, 10.0],
            "fit_runtime_seconds": [0.01, 0.01, 0.02, 0.02],
            "inference_method": ["imm"] * 4,
        }
    )
    original = predictions.copy(deep=True)
    summary = object()
    output_csv = tmp_path / "results" / "imm.csv"
    namespace = module["main"].__globals__

    def evaluate(**kwargs):
        options = kwargs["options"]
        assert options.show_plot == ("--no-plot" not in arguments)
        assert options.stride == (2 if "--stride" in arguments else 1)
        assert kwargs["data_file"] == module["DATA_FILE"]
        assert kwargs["imm_python"] == module["IMM_PYTHON"]
        assert set(kwargs) == {"data_file", "imm_python", "options"}
        return predictions, summary

    monkeypatch.setattr(namespace["evaluation"], "run_imm_evaluation", evaluate)
    monkeypatch.setitem(namespace, "OUTPUT_DIR", output_csv.parent)
    monkeypatch.setitem(namespace, "SHOW_ROLLING_DIAGNOSTICS_PLOT", diagnostics_enabled)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    try:
        result, returned_summary = module["main"](arguments)
        assert result is predictions and returned_summary is summary
        pd.testing.assert_frame_equal(result, original)
        pd.testing.assert_frame_equal(
            pd.read_csv(output_csv),
            original.rename(
                columns={
                    "negative_log_predictive_density": "gaussian_negative_log_predictive_density",
                    "energy_score_m": "gaussian_energy_score_m",
                }
            ),
        )
        assert len(shown) == expected_plots
        for figure in shown:
            assert figure._suptitle.get_text() == "IMM"
            np.testing.assert_allclose(figure.axes[0].lines[0].get_xdata(), [0, 2.5])
    finally:
        for figure in shown:
            plt.close(figure)


@pytest.mark.parametrize(
    ("script_name", "title", "expected_x_coordinates"),
    (
        (
            "plot_shiptech_trajectory.py",
            "Shiptech-Trajektorie mit Fahrtrichtung",
            [0.0, 3.0, 6.0],
        ),
        (
            "plot_br24_imm_tracked_trajectory.py",
            "IMM-Track mit Fahrtrichtung",
            [0.0, 3.0, 6.0],
        ),
    ),
)
def test_processed_trajectory_plot_script_loads_its_configured_csv(
    tmp_path,
    monkeypatch,
    script_name,
    title,
    expected_x_coordinates,
):
    """Each entrypoint plots an interchangeable processed position CSV."""
    input_csv = tmp_path / "processed_trajectory.csv"
    pd.DataFrame(
        {
            "time": [0.0, 10.0, 20.0],
            "x": [0.0, 3.0, 6.0],
            "y": [0.0, 4.0, 8.0],
        }
    ).to_csv(input_csv, index=False)

    module = runpy.run_path(PROJECT_ROOT / "scripts" / "data_exploration" / script_name)
    monkeypatch.setitem(module["main"].__globals__, "INPUT_CSV", input_csv)
    monkeypatch.setitem(module["main"].__globals__, "DIRECTION_ARROW_STEP", 1)
    if script_name == "plot_br24_imm_tracked_trajectory.py":
        monkeypatch.setitem(module["main"].__globals__, "SHOW_REFERENCE", False)
    monkeypatch.setattr(module["plotting"].plt, "show", lambda: None)
    try:
        module["main"]()

        trajectory_axis = plt.gcf().axes[0]
        assert trajectory_axis.get_title() == title
        assert trajectory_axis.lines[0].get_marker() == "None"
        assert trajectory_axis.lines[0].get_linestyle() == "-"
        assert [arrow.get_position() for arrow in trajectory_axis.texts] == [(3.0, 4.0)]
        np.testing.assert_allclose(
            trajectory_axis.lines[0].get_xdata(),
            expected_x_coordinates,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    ("show_track", "show_reference", "missing", "expected"),
    [
        (True, True, None, ["track", "reference"]),
        (False, True, None, ["reference"]),
        (True, False, None, ["track"]),
        (True, True, "reference", ["track"]),
        (True, True, "reference_y", ["track"]),
        (True, True, "file", []),
        (False, False, None, []),
    ],
)
def test_br24_imm_plot_overlays_available_trajectories(
    tmp_path, monkeypatch, show_track, show_reference, missing, expected
):
    tracked_csv = tmp_path / "tracked.csv"
    if missing != "file":
        data = pd.DataFrame({"time": [5, 8, 10], "x": [1, 2, 3], "y": [3, 4, 5]})
        if missing != "reference":
            data["ground_truth_x"] = [100, 110, 120]
        if missing not in {"reference", "reference_y"}:
            data["ground_truth_y"] = [20, np.nan, 30]
        data.to_csv(tracked_csv, index=False)

    script = (
        PROJECT_ROOT / "scripts/data_exploration/plot_br24_imm_tracked_trajectory.py"
    )
    module = runpy.run_path(script)
    settings = module["main"].__globals__
    assert "SENSOR_CSV" not in settings
    for name, value in {
        "INPUT_CSV": tracked_csv,
        "SHOW_IMM_TRACK": show_track,
        "SHOW_REFERENCE": show_reference,
    }.items():
        monkeypatch.setitem(settings, name, value)
    monkeypatch.setattr(plt, "show", lambda: None)
    original_figures = set(plt.get_fignums())

    try:
        module["main"]()
        new_figures = set(plt.get_fignums()) - original_figures
        assert len(new_figures) == bool(expected)
        if not expected:
            return
        axis = plt.figure(new_figures.pop()).axes[0]
        assert len(axis.lines) == len(expected)
        assert axis.get_aspect() == 1.0
        labels = []
        for kind, line in zip(expected, axis.lines, strict=True):
            if kind == "track":
                assert line.get_color() == "#24557A"
                assert line.get_linestyle() == "-"
                np.testing.assert_array_equal(line.get_xdata(), [1, 2, 3])
                labels.append(settings["TRAJECTORY_LABEL"])
            else:
                assert line.get_color() == "#9CA3AF"
                assert line.get_linestyle() == "--"
                np.testing.assert_array_equal(line.get_xdata(), [100, 120])
                np.testing.assert_array_equal(line.get_ydata(), [20, 30])
                assert axis.get_xlim()[1] >= 120
                labels.append("Referenz")
        assert [text.get_text() for text in axis.get_legend().get_texts()][
            : len(labels)
        ] == labels
    finally:
        for number in set(plt.get_fignums()) - original_figures:
            plt.close(number)


def test_br24_reference_plot_uses_raw_points_within_radar_window(tmp_path, monkeypatch):
    reference_csv = tmp_path / "reference.csv"
    sensor_csv = tmp_path / "sensor.csv"
    pd.DataFrame(
        {
            "time": [1.0, 5.0, 7.0, 10.0, 12.0],
            "x": [0.0, 3.0, 6.0, 9.0, 12.0],
            "y": [0.0, 4.0, 8.0, 12.0, 16.0],
        }
    ).to_csv(reference_csv, index=False)
    pd.DataFrame({"Time": [10.0, 5.0]}).to_csv(sensor_csv, index=False)
    script = PROJECT_ROOT / "scripts/data_exploration/plot_br24_reference_trajectory.py"
    module = runpy.run_path(script)
    monkeypatch.setitem(module["main"].__globals__, "INPUT_CSV", reference_csv)
    monkeypatch.setitem(module["main"].__globals__, "SENSOR_CSV", sensor_csv)
    monkeypatch.setitem(module["main"].__globals__, "DIRECTION_ARROW_STEP", 1)
    monkeypatch.setattr(module["plotting"].plt, "show", lambda: None)

    try:
        module["main"]()
        line = plt.gcf().axes[0].lines[0]
        assert line.get_marker() == "None"
        assert line.get_linestyle() == "-"
        assert [arrow.get_position() for arrow in plt.gcf().axes[0].texts] == [
            (6.0, 8.0)
        ]
        np.testing.assert_allclose(line.get_xdata(), [3.0, 6.0, 9.0])
        np.testing.assert_allclose(line.get_ydata(), [4.0, 8.0, 12.0])
    finally:
        plt.close("all")


@pytest.mark.parametrize("associated", [False, True])
def test_br24_bayesian_plot_tracks_every_cycle_without_reference_input(
    tmp_path, monkeypatch, associated
):
    """The displayed track is online SMC output, including missed cycles."""
    script = (
        PROJECT_ROOT
        / "scripts/data_exploration/plot_br24_bayesian_ctrv_tracked_trajectory.py"
    )
    assert script.exists()
    module = runpy.run_path(script)
    input_csv = tmp_path / "radar.csv"
    radar = pd.DataFrame(
        {
            "time": [10.0, 10.0, 11.5, 14.0],
            "cycle_counter": [4, 4, 5, 6],
            "sensor_x": [100.0] * 4,
            "sensor_y": [-20.0] * 4,
            "sensor_yaw": [0.0] * 4,
            "detection_id": [10, 9, 10, np.nan],
            "range": [200.0, 10.0, 10.0, np.nan],
            "azimuth": [0.0, 0.0, 0.0, np.nan],
            "std_range": [0.5, 0.5, 0.5, np.nan],
            "std_azimuth": [0.0, 0.0, 0.0, np.nan],
            "x_relative": [200.0, 10.0, 10.0, np.nan],
            "y_relative": [0.0, 0.0, 0.0, np.nan],
            "ground_truth_x": [9999.0] * 4,
            "ground_truth_y": [-9999.0] * 4,
            "ground_truth_yaw": [0.0] * 4,
            "ground_truth_velocity": [0.0] * 4,
        }
    )
    if associated:
        radar = pd.DataFrame(
            {
                "time": [10.0, 11.5, 14.0],
                "cycle_counter": [4, 5, 8],
                "detection_id": [9, 10, 21],
                "x": [110.0, 111.0, 113.0],
                "y": [-20.0] * 3,
                "cov_xx": [0.25] * 3,
                "cov_xy": [0.01] * 3,
                "cov_yy": [0.1] * 3,
                "ground_truth_x": [9999.0] * 3,
                "ground_truth_y": [-9999.0] * 3,
            }
        )
    radar.to_csv(input_csv, index=False)
    globals_ = module["main"].__globals__
    monkeypatch.setitem(globals_, "INPUT_CSV", input_csv)
    monkeypatch.setitem(globals_, "DIRECTION_ARROW_STEP", 1)
    monkeypatch.setitem(
        globals_,
        "SMC_CONFIG",
        SequentialMonteCarloCTRVConfig(particle_count=128, posterior_draw_count=16),
    )
    monkeypatch.setattr(module["plotting"].plt, "show", lambda: None)
    plotted_data = []
    plot_trajectory = module["plotting"].plot_processed_trajectory

    def record_and_plot(data, **kwargs):
        plotted_data.append(data.copy())
        return plot_trajectory(data, **kwargs)

    monkeypatch.setattr(
        module["plotting"], "plot_processed_trajectory", record_and_plot
    )
    try:
        module["main"]()
        axis = plt.gcf().axes[0]
        first_x = np.asarray(axis.lines[0].get_xdata()).copy()
        assert axis.lines[0].get_marker() == "None"
        assert axis.lines[0].get_linestyle() == "-"
        first_y = np.asarray(axis.lines[0].get_ydata()).copy()
        assert [arrow.get_position() for arrow in axis.texts] == [
            (first_x[1], first_y[1])
        ]
        assert len(first_x) == 3
        assert abs(first_x[0] - 110.0) < 2.0
        assert abs(first_y[0] + 20.0) < 2.0
        assert plotted_data[0]["time"].tolist() == [10.0, 11.5, 14.0]
        assert not np.allclose(first_x[1:], 110.0)
        assert (
            axis.get_title()
            == "Bayesian-CTRV-getrackte BR24-Zieltrajektorie mit Fahrtrichtung"
        )
        plt.close("all")

        radar["ground_truth_x"] = -1e6
        radar["ground_truth_y"] = 1e6
        radar["ground_truth_yaw"] = 2.0
        radar["ground_truth_velocity"] = 1000.0
        radar.to_csv(input_csv, index=False)
        module["main"]()
        axis = plt.gcf().axes[0]
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), first_x)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), first_y)
    finally:
        plt.close("all")
