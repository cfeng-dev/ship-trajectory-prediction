"""CSV-only exploration preserves forecast cohorts and spatial meaning."""

import importlib
import os
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


def _module():
    return importlib.import_module("bayestraj.validation.evaluation_viewer")


def _write_csvs(directory, *, student=True, route=True):
    directory.mkdir(exist_ok=True)
    for method, offset in (("imm", 1.0), ("smc", 0.0)):
        table = pd.DataFrame(
            {
                "window_index": [10, 10, 20, 20] if method == "imm" else [0, 0, 1, 1],
                "forecast_origin_seconds": [100.0, 100.0, 105.0, 105.0],
                "horizon_step": [1, 2, 1, 2],
                "horizon_seconds": [2.5, 5.0, 2.5, 5.0],
                "prediction_count": 2,
                "x_actual": [10.0, 15.0, 20.0, 25.0],
                "y_actual": [0.0, 0.0, 5.0, 10.0],
                "point_estimate": "mean",
                "position_error_m": np.array([3.0, 4.0, 5.0, 12.0]) + offset,
                "gaussian_energy_score_m": [2.0, 4.0, 6.0, 10.0],
                "gaussian_negative_log_predictive_density": [-1.0, 3.0, 5.0, 7.0],
                "fit_runtime_seconds": [0.01, 0.01, 0.02, 0.02],
                "inference_method": method,
                "model_variant": "imm" if method == "imm" else "bayesian",
                "joint_covered_50": [True, False, False, True],
                "joint_covered_90": [True, True, False, True],
            }
        )
        table["x_mean"] = table["x_actual"] + table["position_error_m"]
        table["y_mean"] = table["y_actual"]
        table["x_median"] = table["x_mean"] + 1.0
        table["y_median"] = table["y_actual"]
        if student:
            table["student_t_negative_log_predictive_density"] = [0.5, 1.5, 2.5, 3.5]
        if route:
            for name in ("actual", "mean", "median"):
                for coordinate in ("x", "y"):
                    table[f"{coordinate}_{name}_route"] = table[f"{coordinate}_{name}"]
            table["forecast_origin_x_route"] = [5.0, 5.0, 15.0, 15.0]
            table["forecast_origin_y_route"] = [0.0, 0.0, 0.0, 0.0]
        table.to_csv(directory / f"{method}.csv", index=False)
    return directory


def test_saved_forecasts_share_physical_origins_and_reuse_existing_metrics(tmp_path):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    np.testing.assert_array_equal(data.origins, [100.0, 105.0])
    np.testing.assert_array_equal(data.elapsed, [0.0, 5.0])
    smc = data.models["Bayesian CTRV (SMC)"]
    np.testing.assert_allclose(smc.metrics["ade_m"], [3.5, 8.5])
    np.testing.assert_allclose(smc.metrics["fde_m"], [4.0, 12.0])
    np.testing.assert_allclose(smc.metrics["rmse_m"], [np.sqrt(12.5), np.sqrt(84.5)])
    np.testing.assert_allclose(
        smc.metrics["mean_negative_log_predictive_density"], [1, 6]
    )
    np.testing.assert_allclose(
        smc.metrics["mean_student_t_negative_log_predictive_density"], [1, 3]
    )
    np.testing.assert_allclose(smc.forecasts[0], [[13, 0], [19, 0]])
    np.testing.assert_allclose(smc.origin_positions, [[5, 0], [15, 0]])
    assert data.nearest_index(4.0) == 1
    assert data.nearest_index(-10.0) == 0


def _write_observations(path):
    pd.DataFrame(
        {
            "time": [95.0, 100.0, 102.5, 105.0, 110.0],
            "x": [1.0, 5.5, 10.5, 15.5, 900.0],
            "y": [1.0, 0.5, 0.5, 1.5, 900.0],
            "ground_truth_x": -1000.0,
            "ground_truth_y": -1000.0,
        }
    ).to_csv(path, index=False)
    return path


def test_observation_history_keeps_source_time_and_excludes_future_samples(tmp_path):
    directory = _write_csvs(tmp_path / "forecasts")
    observations = _write_observations(tmp_path / "observations.csv")
    data = _module().load_evaluation_directory(directory, observations_csv=observations)
    np.testing.assert_allclose(
        data.observations.time_seconds, [95, 100, 102.5, 105, 110]
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
        np.testing.assert_allclose(
            lines["Observations through N"].get_xydata(),
            [[1, 1], [5.5, 0.5], [10.5, 0.5], [15.5, 1.5]],
        )
        np.testing.assert_allclose(
            lines["Current position"].get_xydata(), [[15.5, 1.5]]
        )
        assert lines["Observations through N"].get_color() == "#24557A"
        assert lines["Current position"].get_color() == "#D97706"
        assert not plot.trajectory_axis.collections
        np.testing.assert_allclose(plot.trajectory_axis.get_xlim(), [-34.5, 65.5])
        np.testing.assert_allclose(
            lines["Bayesian CTRV (SMC)"].get_xydata(), [[25, 5], [37, 10]]
        )
        np.testing.assert_allclose(lines["IMM"].get_xydata(), [[26, 5], [38, 10]])
        imm_links = [
            line
            for line in plot.trajectory_axis.lines
            if line.get_linestyle() == "--"
            and line.get_color() == data.models["IMM"].color
        ]
        assert not imm_links
        links = [
            line
            for line in plot.trajectory_axis.lines
            if line.get_linestyle() == "--"
            and line.get_color() == data.models["Bayesian CTRV (SMC)"].color
        ]
        assert not links
        assert "Connection to current position" not in [
            entry.get_text() for entry in plot.trajectory_axis.get_legend().get_texts()
        ]
        plot.draw(data, 0, options, tuple(data.models))
        history = next(
            line
            for line in plot.trajectory_axis.lines
            if line.get_label() == "Observations through N"
        )
        np.testing.assert_allclose(history.get_xydata(), [[1, 1], [5.5, 0.5]])
        plot.draw(data, 1, options, ("Bayesian CTRV (SMC)",))
        lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
        np.testing.assert_allclose(
            lines["Current position"].get_xydata(), [[15.5, 1.5]]
        )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize(
    "problem", ["duplicate", "nonfinite", "time_offset", "missing_column"]
)
def test_invalid_observation_files_are_rejected_without_replacing_them_with_reference(
    tmp_path, problem
):
    directory = _write_csvs(tmp_path / "forecasts")
    path = _write_observations(tmp_path / "observations.csv")
    table = pd.read_csv(path)
    if problem == "duplicate":
        table.loc[1, "time"] = table.loc[0, "time"]
    elif problem == "nonfinite":
        table.loc[1, "x"] = np.nan
    elif problem == "time_offset":
        table["time"] -= 95
    else:
        table.drop(columns="x", inplace=True)
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Observation"):
        _module().load_evaluation_directory(directory, observations_csv=path)


def test_missing_observation_at_origin_is_not_interpolated_or_called_current(tmp_path):
    directory = _write_csvs(tmp_path / "forecasts")
    path = _write_observations(tmp_path / "observations.csv")
    table = pd.read_csv(path)
    table[table["time"] != 105].to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory, observations_csv=path)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
        assert "Current position" not in lines
        np.testing.assert_allclose(
            lines["Latest observation"].get_xydata(), [[10.5, 0.5]]
        )
        assert "Connection to current position" not in [
            entry.get_text() for entry in plot.trajectory_axis.get_legend().get_texts()
        ]
        assert not any(
            line.get_linestyle() == "--"
            and line.get_color() in {model.color for model in data.models.values()}
            for line in plot.trajectory_axis.lines
        )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("bad_score", [None, np.nan, np.inf])
def test_student_t_is_only_offered_for_complete_paired_scores(tmp_path, bad_score):
    directory = _write_csvs(tmp_path)
    path = directory / "imm.csv"
    table = pd.read_csv(path)
    if bad_score is None:
        table.drop(columns="student_t_negative_log_predictive_density", inplace=True)
    else:
        table.loc[0, "student_t_negative_log_predictive_density"] = bad_score
        table["squared_mahalanobis_distance"] = 0.0
    table.to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory)
    assert (
        "mean_student_t_negative_log_predictive_density" not in data.available_metrics
    )
    assert "mean_negative_log_predictive_density" in data.available_metrics


def test_legacy_vi_student_t_nlpd_is_recovered_without_changing_csvs(tmp_path):
    from scipy.stats import multivariate_normal, multivariate_t

    directory = _write_csvs(tmp_path)
    table = pd.read_csv(directory / "smc.csv")
    table["inference_method"] = "vi"
    table["configured_observation_count"] = 7
    table.drop(columns="student_t_negative_log_predictive_density", inplace=True)
    covariance = np.array([[4.0, 1.3], [1.3, 9.0]])
    errors = (
        table[["x_actual", "y_actual"]].to_numpy()
        - table[["x_mean", "y_mean"]].to_numpy()
    )
    table["gaussian_negative_log_predictive_density"] = -multivariate_normal.logpdf(
        errors, cov=covariance
    )
    table["squared_mahalanobis_distance"] = np.einsum(
        "ni,ij,nj->n", errors, np.linalg.inv(covariance), errors
    )
    table.to_csv(directory / "vi.csv", index=False)
    original_files = {path: path.read_bytes() for path in directory.glob("*.csv")}
    data = _module().load_evaluation_directory(directory)
    metric = "mean_student_t_negative_log_predictive_density"
    assert metric in data.available_metrics
    expected = -multivariate_t.logpdf(errors, shape=covariance * 3 / 5, df=5)
    np.testing.assert_allclose(
        data.models["Bayesian CTRV (VI, T=7)"].metrics[metric],
        [np.mean(expected[:2]), np.mean(expected[2:])],
    )
    np.testing.assert_allclose(
        data.models["Bayesian CTRV (SMC)"].metrics[metric], [1, 3]
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        top_metric=metric
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        assert plot.metric_axes[0].get_ylabel() == "NLPD (Student-t, ν=5)"
        lines = {line.get_label(): line for line in plot.metric_axes[0].lines}
        for label, model in data.models.items():
            np.testing.assert_allclose(lines[label].get_ydata(), model.metrics[metric])
    finally:
        plt.close(plot.figure)
    assert all(
        path.read_bytes() == original for path, original in original_files.items()
    )


@pytest.mark.parametrize("bad_distance", [np.nan, np.inf, -1, "invalid"])
def test_legacy_student_t_is_not_derived_without_valid_distances(
    tmp_path, bad_distance
):
    directory = _write_csvs(tmp_path)
    path = directory / "imm.csv"
    table = pd.read_csv(path)
    table.drop(columns="student_t_negative_log_predictive_density", inplace=True)
    table["squared_mahalanobis_distance"] = bad_distance
    table.to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory)
    assert (
        "mean_student_t_negative_log_predictive_density" not in data.available_metrics
    )


def test_conflicting_reference_positions_at_the_same_target_time_are_rejected(tmp_path):
    directory = _write_csvs(tmp_path)
    for path in directory.glob("*.csv"):
        table = pd.read_csv(path)
        table.loc[2:, "forecast_origin_seconds"] = 102.5
        table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="reference.*target time"):
        _module().load_evaluation_directory(directory)


@pytest.mark.parametrize(
    "column", ["x_actual_route", "x_mean_route", "forecast_origin_x_route"]
)
def test_nonfinite_route_geometry_is_rejected(tmp_path, column):
    directory = _write_csvs(tmp_path)
    path = directory / "imm.csv"
    table = pd.read_csv(path)
    table.loc[0, column] = np.nan
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="coordinate|geometry|finite"):
        _module().load_evaluation_directory(directory)


def test_legacy_forecasts_use_saved_coordinates_without_inventing_origins(tmp_path):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path, route=False))
    assert data.models["IMM"].origin_positions is None
    np.testing.assert_allclose(data.models["IMM"].forecasts[0], [[14, 0], [20, 0]])


def test_mismatched_horizons_are_rejected_by_the_shared_reader(tmp_path):
    directory = _write_csvs(tmp_path)
    path = directory / "imm.csv"
    table = pd.read_csv(path)
    table.loc[table.horizon_step == 2, "horizon_seconds"] = 6.0
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="horizon_seconds"):
        _module().load_evaluation_directory(directory)


def test_route_forecasts_must_represent_the_saved_position_errors(tmp_path):
    directory = _write_csvs(tmp_path)
    path = directory / "imm.csv"
    table = pd.read_csv(path)
    table["x_mean_route"] += 100
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="route.*error"):
        _module().load_evaluation_directory(directory)


def test_unmatched_origins_do_not_enter_the_metrics_or_reference(tmp_path):
    directory = _write_csvs(tmp_path)
    path = directory / "smc.csv"
    table = pd.read_csv(path)
    extra = table.iloc[:2].copy()
    extra["window_index"] = 50
    extra["forecast_origin_seconds"] = 90.0
    pd.concat([extra, table]).to_csv(path, index=False)
    with pytest.warns(UserWarning, match="unmatched origins"):
        data = _module().load_evaluation_directory(directory)
    np.testing.assert_array_equal(data.origins, [100, 105])
    np.testing.assert_array_equal(data.reference_times, [102.5, 105, 107.5, 110])


def test_plot_uses_one_metric_per_axis_and_matching_colors_and_time(tmp_path):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    plot = plotting.EvaluationPlot()
    options = settings.ViewerOptions(single_metric_layout=False)
    assert not options.follow_metric_time
    plot.draw(data, 1, options, tuple(data.models))
    plot.figure.canvas.draw()
    for axis, metric in zip(
        plot.metric_axes, ("ade_m", "mean_negative_log_predictive_density"), strict=True
    ):
        lines = {line.get_label(): line for line in axis.lines}
        np.testing.assert_allclose(
            lines["IMM"].get_ydata(), data.models["IMM"].metrics[metric]
        )
        np.testing.assert_allclose(lines["_current_time"].get_xdata(), [5, 5])
        assert lines["IMM"].get_color() == data.models["IMM"].color
        for label in data.models:
            assert lines[label].get_marker() in ("None", "", " ")
        assert axis.get_xlim() == (0, 5)
    assert plot.trajectory_axis.get_aspect() == 1.0
    plot.draw(
        data,
        0,
        replace(
            options, top_metric="fde_m", follow_metric_time=True, metric_window_width=3
        ),
        ("IMM",),
    )
    assert plot.metric_axes[0].get_xlim() == (0, 3)
    assert plot.metric_axes[0].get_ylabel() == "FDE [m]"
    assert "Bayesian CTRV (SMC)" not in [
        line.get_label() for line in plot.metric_axes[0].lines
    ]
    plt.close(plot.figure)


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("point_estimate", ["mean", "median"])
def test_trajectory_legend_identifies_saved_estimate_without_changing_metric_labels(
    tmp_path, language, point_estimate
):
    directory = _write_csvs(tmp_path)
    for method, count in (("vi", 4), ("mcmc", 7)):
        table = pd.read_csv(directory / "smc.csv")
        table["inference_method"] = method
        table["configured_observation_count"] = count
        table.to_csv(directory / f"{method}.csv", index=False)
    for path in directory.glob("*.csv"):
        table = pd.read_csv(path)
        table["point_estimate"] = point_estimate
        table["position_error_m"] = np.hypot(
            table[f"x_{point_estimate}"] - table["x_actual"],
            table[f"y_{point_estimate}"] - table["y_actual"],
        )
        table.to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        language=language, single_metric_layout=False
    )
    model_name = "Bayessches CTRV" if language == "de" else "Bayesian CTRV"
    estimate_name = (
        {"mean": "Mittelwert", "median": "Median"}[point_estimate]
        if language == "de"
        else point_estimate
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        labels = [
            entry.get_text() for entry in plot.trajectory_axis.get_legend().get_texts()
        ]
        assert labels[-4:] == [
            f"IMM ({estimate_name})",
            f"{model_name} (SMC, {estimate_name})",
            f"{model_name} (VI, T=4, {estimate_name})",
            f"{model_name} (MCMC, T=7, {estimate_name})",
        ]
        assert labels[0] == (
            "Referenztrajektorie" if language == "de" else "Reference trajectory"
        )
        for axis in plot.metric_axes:
            legend = axis.get_legend()
            horizon_label = (
                "Vorhersagehorizont" if language == "de" else "Forecast horizon"
            )
            assert legend.get_title().get_text() == f"{horizon_label}: H = 2"
            assert legend.get_alignment() == "left"
            assert [entry.get_text() for entry in axis.get_legend().get_texts()] == [
                "IMM",
                f"{model_name} (SMC)",
                f"{model_name} (VI, T=4)",
                f"{model_name} (MCMC, T=7)",
            ]
        for line, model in zip(
            plot.trajectory_axis.lines[-4:], data.models.values(), strict=True
        ):
            np.testing.assert_allclose(line.get_xydata(), model.forecasts[1])
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("single_metric_layout", [False, True])
@pytest.mark.parametrize("show_forecasts", [False, True])
def test_metric_and_trajectory_models_are_independent(
    tmp_path, single_metric_layout, show_forecasts
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        single_metric_layout=single_metric_layout
    )
    trajectory_models = ("Bayesian CTRV (SMC)",) if show_forecasts else ()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, ("IMM",), trajectory_models=trajectory_models)
        trajectory_lines = {
            line.get_label(): line for line in plot.trajectory_axis.lines
        }
        assert "Reference trajectory" in trajectory_lines
        assert "IMM" not in trajectory_lines
        assert ("Bayesian CTRV (SMC)" in trajectory_lines) is show_forecasts
        if show_forecasts:
            np.testing.assert_allclose(
                trajectory_lines["Bayesian CTRV (SMC)"].get_xydata(),
                data.models["Bayesian CTRV (SMC)"].forecasts[1],
            )
            assert trajectory_lines["Bayesian CTRV (SMC)"].get_color() == (
                data.models["Bayesian CTRV (SMC)"].color
            )
        for axis in plot.metric_axes:
            if axis.get_visible():
                assert [
                    entry.get_text() for entry in axis.get_legend().get_texts()
                ] == ["IMM"]
                np.testing.assert_allclose(
                    axis.lines[0].get_ydata(),
                    data.models["IMM"].metrics[
                        options.top_metric
                        if axis is plot.metric_axes[0]
                        else options.bottom_metric
                    ],
                )
        plot.draw(
            data,
            1,
            replace(options, show_reference_trajectory=False),
            ("IMM",),
            trajectory_models=(),
        )
        assert plot.trajectory_axis.get_legend() is None
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("single_metric_layout", [False, True])
@pytest.mark.parametrize(
    "top_metric",
    [
        "mean_negative_log_predictive_density",
        "mean_student_t_negative_log_predictive_density",
        "fit_runtime_seconds",
    ],
)
def test_metric_symlog_preserves_signed_scores_runtime_and_legend_spacing(
    tmp_path, single_metric_layout, top_metric
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    models = {}
    for label, model in data.models.items():
        scores = np.array([-2.0, 0.0] if label == "IMM" else [5.0, 3800.0])
        models[label] = replace(
            model,
            metrics={
                **model.metrics,
                "mean_negative_log_predictive_density": scores,
                "mean_student_t_negative_log_predictive_density": scores,
                "fit_runtime_seconds": np.array([0.002, 10000.0]),
            },
        )
    data = replace(data, models=models)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions(
        single_metric_layout=single_metric_layout,
        top_metric=top_metric,
        bottom_metric="fit_runtime_seconds",
        metric_y_scale="symlog",
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        viewport = [plot.trajectory_axis.get_xlim(), plot.trajectory_axis.get_ylim()]
        renderer = plot.figure.canvas.get_renderer()
        for axis, metric in zip(
            plot.metric_axes, (options.top_metric, options.bottom_metric), strict=True
        ):
            if not axis.get_visible():
                continue
            assert axis.get_yscale() == "symlog"
            lines = {line.get_label(): line for line in axis.lines}
            values = np.concatenate(
                [model.metrics[metric] for model in models.values()]
            )
            lower, upper = axis.get_ylim()
            assert lower <= values.min() and upper >= values.max()
            legend_bottom = axis.get_legend().get_window_extent(renderer).y0
            for label, model in models.items():
                line = lines[label]
                np.testing.assert_array_equal(line.get_ydata(), model.metrics[metric])
                pixels = axis.transData.transform(line.get_xydata())
                assert pixels[:, 1].max() < legend_bottom - 5
            small = 0.002 if metric == "fit_runtime_seconds" else 5.0
            pixels = axis.transData.transform([[0, 0], [0, small]])[:, 1]
            assert pixels[1] - pixels[0] > 10
        assert plot.trajectory_axis.get_yscale() == "linear"
        plot.draw(
            data, 1, replace(options, metric_y_scale="linear"), tuple(data.models)
        )
        plot.figure.canvas.draw()
        assert all(
            axis.get_yscale() == "linear"
            for axis in plot.metric_axes
            if axis.get_visible()
        )
        np.testing.assert_allclose(plot.trajectory_axis.get_ylim(), viewport[1])
        np.testing.assert_allclose(
            np.mean(plot.trajectory_axis.get_xlim()), np.mean(viewport[0])
        )
    finally:
        plt.close(plot.figure)


def test_symlog_handles_all_zero_scores(tmp_path):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    for model in data.models.values():
        model.metrics["ade_m"][:] = 0
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        metric_y_scale="symlog"
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 0, options, tuple(data.models))
        plot.figure.canvas.draw()
        assert plot.metric_axes[0].get_yscale() == "symlog"
        lower, upper = plot.metric_axes[0].get_ylim()
        assert np.isfinite([lower, upper]).all() and lower <= 0 < upper
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("scale", ["log", "", None])
def test_metric_y_scale_defaults_to_linear_and_rejects_unsupported_scales(scale):
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions
    assert options().metric_y_scale == "linear"
    with pytest.raises(ValueError, match="linear.*symlog"):
        options(metric_y_scale=scale)


@pytest.mark.parametrize("single_metric_layout", [False, True])
@pytest.mark.parametrize("language", ["en", "de"])
def test_coordinate_display_scales_all_trajectory_layers_but_keeps_metric_units(
    tmp_path, single_metric_layout, language
):
    data = _module().load_evaluation_directory(
        _write_csvs(tmp_path / "forecasts"),
        observations_csv=_write_observations(tmp_path / "observations.csv"),
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        single_metric_layout=single_metric_layout,
        language=language,
        metric_y_scale="symlog",
        show_reference_forecast_segment=True,
        show_reference_points=True,
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        positions = {
            line.get_label(): line.get_xydata().copy()
            for line in plot.trajectory_axis.lines
        }
        metric_lines = [
            {line.get_label(): line.get_xydata().copy() for line in axis.lines}
            for axis in plot.metric_axes
        ]
        y_limits = plot.trajectory_axis.get_ylim()
        center_x = np.mean(plot.trajectory_axis.get_xlim())
        plot.draw(
            data, 1, replace(options, coordinate_display_mode="km"), tuple(data.models)
        )
        plot.figure.canvas.draw()
        for line in plot.trajectory_axis.lines:
            np.testing.assert_allclose(
                line.get_xydata(), positions[line.get_label()] / 1000
            )
        assert plot.trajectory_axis.get_xlabel() == (
            "Ostkoordinate x [km]" if language == "de" else "Easting x [km]"
        )
        assert plot.trajectory_axis.get_ylabel() == (
            "Nordkoordinate y [km]" if language == "de" else "Northing y [km]"
        )
        np.testing.assert_allclose(
            np.array(plot.trajectory_axis.get_ylim()) * 1000, y_limits
        )
        assert np.mean(plot.trajectory_axis.get_xlim()) * 1000 == pytest.approx(
            center_x
        )
        for axis, original_lines in zip(plot.metric_axes, metric_lines, strict=True):
            if not axis.get_visible():
                continue
            assert axis.get_yscale() == "symlog"
            assert "[km]" not in axis.get_ylabel()
            for line in axis.lines:
                np.testing.assert_array_equal(
                    line.get_xydata(), original_lines[line.get_label()]
                )
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        for line in plot.trajectory_axis.lines:
            np.testing.assert_allclose(line.get_xydata(), positions[line.get_label()])
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("single_metric_layout", [False, True])
def test_coordinate_display_preserves_manual_zoom_without_follow_ship(
    tmp_path, single_metric_layout
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        single_metric_layout=single_metric_layout, follow_ship=False
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 0, options, tuple(data.models))
        plot.figure.canvas.draw()
        plot.trajectory_axis.set_xlim(5, 25)
        plot.trajectory_axis.set_ylim(-6, 14)
        plot.figure.canvas.draw()
        y_limits = plot.trajectory_axis.get_ylim()
        center_x = np.mean(plot.trajectory_axis.get_xlim())
        kilometers = replace(options, coordinate_display_mode="km")
        for index in (0, 1):
            plot.draw(data, index, kilometers, tuple(data.models))
            plot.figure.canvas.draw()
            np.testing.assert_allclose(
                np.array(plot.trajectory_axis.get_ylim()) * 1000, y_limits
            )
            assert np.mean(plot.trajectory_axis.get_xlim()) * 1000 == pytest.approx(
                center_x
            )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("mode", ["gps", "", None])
def test_coordinate_display_defaults_to_meters_and_rejects_unsupported_modes(mode):
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions
    assert options().coordinate_display_mode == "m"
    with pytest.raises(ValueError, match="m.*km"):
        options(coordinate_display_mode=mode)


def test_single_metric_layout_places_metric_above_trajectory_and_restores_view(
    tmp_path,
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions()
    assert options.single_metric_layout
    combined_options = replace(options, single_metric_layout=False)
    plot = plotting.EvaluationPlot()
    axes = (plot.trajectory_axis, *plot.metric_axes)
    try:
        plot.draw(data, 0, combined_options, tuple(data.models))
        plot.figure.canvas.draw()
        combined_width = plot.metric_axes[0].get_position().width
        for index in (0, 1):
            plot.draw(
                data,
                index,
                options,
                tuple(data.models),
            )
            plot.figure.canvas.draw()
            assert plot.trajectory_axis.get_visible()
            assert plot.trajectory_axis.get_in_layout()
            assert not plot.metric_axes[1].get_visible()
            assert not plot.metric_axes[1].get_in_layout()
            assert not plot.metric_axes[1].lines
            metric_axis = plot.metric_axes[0]
            bounds = metric_axis.get_position()
            assert bounds.x0 < 0.15
            assert bounds.x1 > 0.95
            assert bounds.width > 1.6 * combined_width
            assert bounds.y0 > plot.trajectory_axis.get_position().y1
            lines = {line.get_label(): line for line in metric_axis.lines}
            for label in data.models:
                np.testing.assert_allclose(
                    lines[label].get_ydata(),
                    data.models[label].metrics[options.top_metric],
                )
            np.testing.assert_allclose(
                lines["_current_time"].get_xdata(), [data.elapsed[index]] * 2
            )
            trajectory_lines = {
                line.get_label(): line for line in plot.trajectory_axis.lines
            }
            for label in data.models:
                np.testing.assert_allclose(
                    trajectory_lines[label].get_xydata(),
                    data.models[label].forecasts[index],
                )
        plot.draw(data, 1, combined_options, tuple(data.models))
        plot.figure.canvas.draw()
        assert plot.trajectory_axis.get_visible()
        assert plot.trajectory_axis.get_in_layout()
        assert tuple(plot.figure.axes) == axes
        for axis in plot.metric_axes:
            assert axis.get_visible()
            assert axis.get_in_layout()
            assert axis.get_position().x0 > 0.45
            assert axis.get_position().width < 0.7
        assert {line.get_label() for line in plot.trajectory_axis.lines}.issuperset(
            data.models
        )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("follow_ship", [False, True])
def test_stacked_plots_have_equal_width_and_undistorted_coordinates_after_resize(
    tmp_path, follow_ship, caplog
):
    data = _module().load_evaluation_directory(
        _write_csvs(tmp_path / "forecasts"),
        observations_csv=_write_observations(tmp_path / "observations.csv"),
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions(single_metric_layout=True, follow_ship=follow_ship)
    plot = plotting.EvaluationPlot()
    origin = data.origins[1]
    history = data.observations.positions[data.observations.time_seconds <= origin]
    try:
        for width, height in ((11.5, 7), (17, 9), (8, 8)):
            plot.figure.set_size_inches(width, height)
            plot.draw(data, 1, options, tuple(data.models))
            plot.figure.canvas.draw()
            trajectory = plot.trajectory_axis
            bounds = trajectory.get_position()
            metric_bounds = plot.metric_axes[0].get_position()
            np.testing.assert_allclose(
                [bounds.x0, bounds.x1], [metric_bounds.x0, metric_bounds.x1], atol=1e-5
            )
            assert metric_bounds.y0 > bounds.y1
            origin_px, x_px, y_px = trajectory.transData.transform(
                [[0, 0], [1, 0], [0, 1]]
            )
            assert np.linalg.norm(x_px - origin_px) == pytest.approx(
                np.linalg.norm(y_px - origin_px)
            )
            x_limits, y_limits = trajectory.get_xlim(), trajectory.get_ylim()
            if follow_ship:
                np.testing.assert_allclose(
                    [np.mean(x_limits), np.mean(y_limits)], history[-1]
                )
                assert y_limits[1] - y_limits[0] == pytest.approx(
                    options.ship_view_span
                )
            else:
                points = np.vstack(
                    [data.reference_positions, history]
                    + [model.forecasts[1] for model in data.models.values()]
                )
                assert x_limits[0] <= points[:, 0].min()
                assert x_limits[1] >= points[:, 0].max()
                assert y_limits[0] <= points[:, 1].min()
                assert y_limits[1] >= points[:, 1].max()
        assert not any("Ignoring fixed" in record.message for record in caplog.records)
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("with_observations", [False, True])
@pytest.mark.parametrize("single_metric_layout", [False, True])
def test_disabling_follow_fits_the_route_once_then_keeps_a_stable_view(
    tmp_path, single_metric_layout, with_observations
):
    directory = _write_csvs(tmp_path / "forecasts")
    for path in directory.glob("*.csv"):
        table = pd.read_csv(path)
        offset = (table["forecast_origin_seconds"] - 100) * 200
        for column in table:
            if column.startswith(
                (
                    "x_actual",
                    "y_actual",
                    "x_mean",
                    "y_mean",
                    "x_median",
                    "y_median",
                    "forecast_origin_x",
                    "forecast_origin_y",
                )
            ):
                table[column] += offset
        table.to_csv(path, index=False)
    data = _module().load_evaluation_directory(
        directory,
        observations_csv=_write_observations(tmp_path / "observations.csv")
        if with_observations
        else None,
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions(single_metric_layout=single_metric_layout)
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 0, options, tuple(data.models))
        plot.figure.canvas.draw()
        axis = plot.trajectory_axis
        focused_y_span = abs(np.diff(axis.get_ylim())[0])
        overview = replace(options, follow_ship=False)
        plot.draw(data, 0, overview, tuple(data.models))
        plot.figure.canvas.draw()
        frozen = np.array([axis.get_xlim(), axis.get_ylim()])
        assert frozen[0][0] <= data.reference_positions[:, 0].min()
        assert frozen[0][1] >= data.reference_positions[:, 0].max()
        assert frozen[1][0] <= data.reference_positions[:, 1].min()
        assert frozen[1][1] >= data.reference_positions[:, 1].max()
        assert abs(np.diff(frozen[1])[0]) > focused_y_span
        for index in (0, 1, 0, 1, 0, 1):
            plot.draw(data, index, overview, tuple(data.models))
            plot.figure.canvas.draw()
            current = np.array([axis.get_xlim(), axis.get_ylim()])
            np.testing.assert_allclose(
                current.mean(axis=1), frozen.mean(axis=1), rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(current[1], frozen[1], rtol=0, atol=1e-6)
            # Constrained layout may settle by a fraction of a pixel after a draw.
            pixel_width = abs(np.diff(frozen[0])[0]) / axis.bbox.width
            np.testing.assert_allclose(current[0], frozen[0], rtol=0, atol=pixel_width)
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        assert abs(np.diff(axis.get_ylim())[0]) == pytest.approx(options.ship_view_span)
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("follow_ship", [False, True])
@pytest.mark.parametrize("single_metric_layout", [False, True])
@pytest.mark.parametrize(
    "zoom_bounds",
    [
        ((0.25, 0.25), (0.75, 0.75)),
        ((0.2, 0.4), (0.8, 0.6)),
        ((0.4, 0.2), (0.6, 0.8)),
    ],
    ids=["square", "wide", "tall"],
)
def test_toolbar_zoom_and_pan_survive_redraw_and_follow_the_ship_at_the_chosen_scale(
    tmp_path, follow_ship, single_metric_layout, zoom_bounds
):
    from matplotlib.backend_bases import MouseEvent, NavigationToolbar2

    data = _module().load_evaluation_directory(
        _write_csvs(tmp_path / "forecasts"),
        observations_csv=_write_observations(tmp_path / "observations.csv"),
    )
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions(
        follow_ship=follow_ship, single_metric_layout=single_metric_layout
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 0, options, tuple(data.models))
        canvas = plot.figure.canvas
        canvas.draw()
        axis = plot.trajectory_axis
        before = np.array([axis.get_xlim(), axis.get_ylim()])
        toolbar = NavigationToolbar2(canvas)
        toolbar.zoom()
        start, end = axis.transAxes.transform(zoom_bounds)
        toolbar.press_zoom(MouseEvent("button_press_event", canvas, *start, button=1))
        assert toolbar._zoom_info.axes == [axis]
        plot.draw(data, 1, options, tuple(data.models))
        canvas.draw()
        toolbar.release_zoom(MouseEvent("button_release_event", canvas, *end, button=1))
        canvas.draw()
        zoomed = np.array([axis.get_xlim(), axis.get_ylim()])
        assert np.all(np.abs(np.diff(zoomed)) < 0.8 * np.abs(np.diff(before)))
        if not single_metric_layout:
            assert axis.bbox.width == pytest.approx(axis.bbox.height)
            assert abs(np.diff(zoomed[0])[0]) == pytest.approx(
                abs(np.diff(zoomed[1])[0])
            )
        toolbar.zoom()
        toolbar.pan()
        start = axis.transAxes.transform((0.5, 0.5))
        toolbar.press_pan(MouseEvent("button_press_event", canvas, *start, button=1))
        plot.draw(data, 1, options, tuple(data.models))
        canvas.draw()
        toolbar.drag_pan(
            MouseEvent("motion_notify_event", canvas, *(start + [20, 10]), button=1)
        )
        toolbar.release_pan(
            MouseEvent("button_release_event", canvas, *(start + [20, 10]), button=1)
        )
        canvas.draw()
        panned = np.array([axis.get_xlim(), axis.get_ylim()])
        assert not np.allclose(panned.mean(axis=1), zoomed.mean(axis=1))
        plot.draw(data, 1, options, tuple(data.models))
        canvas.draw()
        after = np.array([axis.get_xlim(), axis.get_ylim()])
        if not single_metric_layout:
            assert axis.bbox.width == pytest.approx(axis.bbox.height)
        np.testing.assert_allclose(np.diff(after), np.diff(panned), rtol=0.05)
        expected_center = (
            data.observations.positions[3] if follow_ship else panned.mean(axis=1)
        )
        np.testing.assert_allclose(after.mean(axis=1), expected_center)
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("with_observations", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "show_reference_trajectory",
        "show_reference_forecast_segment",
        "show_observed_trajectory",
        "show_current_position",
    ],
)
def test_trajectory_layers_are_independent_of_forecasts_metrics_and_viewport(
    tmp_path, with_observations, field
):
    directory = _write_csvs(tmp_path / "forecasts")
    observations = (
        _write_observations(tmp_path / "observations.csv")
        if with_observations
        else None
    )
    data = _module().load_evaluation_directory(directory, observations_csv=observations)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        show_reference_forecast_segment=True
    )
    plot = plotting.EvaluationPlot()
    hidden_labels = {
        "show_reference_trajectory": {
            "Reference trajectory",
        },
        "show_reference_forecast_segment": {
            "Reference forecast segment",
        },
        "show_observed_trajectory": {"Observations through N"}
        if with_observations
        else set(),
        "show_current_position": {"Current position"} if with_observations else set(),
    }
    try:
        plot.draw(data, 1, options, tuple(data.models))
        plot.figure.canvas.draw()
        previous_limits = [
            plot.trajectory_axis.get_xlim(),
            plot.trajectory_axis.get_ylim(),
        ]
        plot.draw(data, 1, replace(options, **{field: False}), tuple(data.models))
        plot.figure.canvas.draw()
        labels = {
            artist.get_label()
            for artist in (
                *plot.trajectory_axis.lines,
                *plot.trajectory_axis.collections,
            )
        }
        if not with_observations:
            assert labels.isdisjoint(
                {
                    "Observations through N",
                    "Current position",
                    "IMM track through forecast origin",
                    "IMM track at forecast origin",
                }
            )
        assert not labels.intersection(hidden_labels[field])
        for other_field, other_labels in hidden_labels.items():
            if other_field != field:
                assert other_labels.issubset(labels)
        np.testing.assert_allclose(
            [plot.trajectory_axis.get_xlim(), plot.trajectory_axis.get_ylim()],
            previous_limits,
            rtol=0,
            atol=abs(np.diff(previous_limits[0])[0]) / plot.trajectory_axis.bbox.width,
        )
        forecast_lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
        metric_lines = {line.get_label(): line for line in plot.metric_axes[0].lines}
        for label, model in data.models.items():
            np.testing.assert_allclose(
                forecast_lines[label].get_xydata(), model.forecasts[1]
            )
            np.testing.assert_allclose(
                metric_lines[label].get_ydata(), model.metrics[options.top_metric]
            )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("single_metric_layout", [False, True])
@pytest.mark.parametrize(
    "trajectory_legend,metric_legend",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_trajectory_and_metric_legends_have_independent_visibility_and_spacing(
    tmp_path, single_metric_layout, trajectory_legend, metric_legend
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    settings = importlib.import_module("evaluation_viewer.settings")
    options = settings.ViewerOptions(single_metric_layout=single_metric_layout)
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        upper_limits = [axis.get_ylim()[1] for axis in plot.metric_axes]
        plot.draw(
            data,
            1,
            replace(
                options,
                show_trajectory_legend=trajectory_legend,
                show_metric_legend=metric_legend,
            ),
            tuple(data.models),
        )
        plot.figure.canvas.draw()
        assert (plot.trajectory_axis.get_legend() is not None) is trajectory_legend
        for axis, upper in zip(plot.metric_axes, upper_limits, strict=True):
            expected = metric_legend and axis.get_visible()
            assert (axis.get_legend() is not None) is expected
            if axis.get_visible():
                if metric_legend:
                    assert axis.get_ylim()[1] == pytest.approx(upper)
                else:
                    assert axis.get_ylim()[1] < upper
    finally:
        plt.close(plot.figure)


def test_reference_points_and_general_legend_visibility(tmp_path):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        single_metric_layout=False
    )
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        assert not options.show_reference_points
        assert not options.show_reference_forecast_segment
        reference = {line.get_label(): line for line in plot.trajectory_axis.lines}
        assert "Reference forecast segment" not in reference
        assert "Reference forecast segment" not in {
            entry.get_text() for entry in plot.trajectory_axis.get_legend().get_texts()
        }
        assert reference["Reference trajectory"].get_marker() in ("None", "", " ")
        plot.draw(
            data,
            1,
            replace(
                options,
                show_reference_points=True,
                show_reference_forecast_segment=True,
                show_trajectory_legend=False,
                show_metric_legend=False,
            ),
            tuple(data.models),
        )
        reference = {line.get_label(): line for line in plot.trajectory_axis.lines}
        assert reference["Reference trajectory"].get_marker() == "o"
        assert reference["Reference forecast segment"].get_marker() == "o"
        assert all(axis.get_legend() is None for axis in plot.figure.axes)
        plot.draw(
            data,
            1,
            replace(
                options,
                show_reference_points=True,
                show_reference_trajectory=False,
                show_reference_forecast_segment=True,
            ),
            tuple(data.models),
        )
        labels = {line.get_label() for line in plot.trajectory_axis.lines}
        assert "Reference trajectory" not in labels
        assert "Reference forecast segment" in labels
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("prediction_count", [1, 2])
def test_all_forecast_lines_keep_only_future_points_without_origin_connections(
    tmp_path, prediction_count
):
    directory = _write_csvs(tmp_path)
    for path in directory.glob("*.csv"):
        table = pd.read_csv(path)
        table = table[table["horizon_step"] <= prediction_count].copy()
        table["prediction_count"] = prediction_count
        table["forecast_origin_x_route"] = 1000.0 if path.stem == "imm" else 2000.0
        table.to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        assert plot.metric_axes[0].get_legend().get_title().get_text() == (
            f"Forecast horizon: H = {prediction_count}"
        )
        lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
        expected = {
            "IMM": [[26.0, 5.0], [38.0, 10.0]],
            "Bayesian CTRV (SMC)": [[25.0, 5.0], [37.0, 10.0]],
        }
        for label, points in expected.items():
            np.testing.assert_allclose(
                lines[label].get_xydata(), points[:prediction_count]
            )
        imm_links = [
            line
            for line in plot.trajectory_axis.lines
            if line.get_linestyle() == "--"
            and line.get_color() == data.models["IMM"].color
        ]
        assert not imm_links
        markers = {
            artist.get_label(): artist for artist in plot.trajectory_axis.collections
        }
        assert not set(data.models).intersection(markers)
        assert not markers
        assert "IMM track through forecast origin" not in lines
        assert "Observations through N" not in lines
        assert "Current position" not in lines
        connections = [
            line
            for line in plot.trajectory_axis.lines
            if line.get_linestyle() == "--"
            and line.get_color() == data.models["Bayesian CTRV (SMC)"].color
        ]
        assert not connections
        np.testing.assert_allclose(
            data.models["Bayesian CTRV (SMC)"].forecasts[1],
            [[25.0, 5.0], [37.0, 10.0]][:prediction_count],
        )
        assert "Connection to IMM track" not in [
            entry.get_text() for entry in plot.trajectory_axis.get_legend().get_texts()
        ]
        expected_limits = [-40.0, 60.0] if prediction_count == 1 else [-35.0, 65.0]
        np.testing.assert_allclose(plot.trajectory_axis.get_xlim(), expected_limits)
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize(
    "route,selected", [(True, ("Bayesian CTRV (SMC)",)), (False, ("IMM",))]
)
def test_missing_or_hidden_imm_origins_do_not_create_a_reference_anchor(
    tmp_path, route, selected
):
    data = _module().load_evaluation_directory(_write_csvs(tmp_path, route=route))
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, selected)
        assert not plot.trajectory_axis.collections
        line = next(
            line
            for line in plot.trajectory_axis.lines
            if line.get_label() == selected[0]
        )
        expected = (
            [[26.0, 5.0], [38.0, 10.0]]
            if selected[0] == "IMM"
            else [[25.0, 5.0], [37.0, 10.0]]
        )
        np.testing.assert_allclose(line.get_xydata(), expected)
        assert not any(
            line.get_linestyle() == "--"
            and line.get_color() == data.models[selected[0]].color
            for line in plot.trajectory_axis.lines
        )
    finally:
        plt.close(plot.figure)


@pytest.mark.parametrize("different_origins", [False, True])
def test_forecasts_stay_unconnected_with_multiple_imm_origins(
    tmp_path, different_origins
):
    directory = _write_csvs(tmp_path)
    extra = pd.read_csv(directory / "imm.csv")
    if different_origins:
        extra["forecast_origin_x_route"] += 10
    extra.to_csv(directory / "imm_other.csv", index=False)
    data = _module().load_evaluation_directory(directory)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        plot.draw(data, 1, options, tuple(data.models))
        connections = [
            line
            for line in plot.trajectory_axis.lines
            if line.get_linestyle() == "--"
            and line.get_color() == data.models["Bayesian CTRV (SMC)"].color
        ]
        assert not connections
    finally:
        plt.close(plot.figure)


def test_cli_help_does_not_import_tk_or_start_inference(monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "tkinter", None)
    cli = importlib.import_module("evaluation_viewer.cli")
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "--input-dir" in output
    assert "--observations-csv" in output


def test_single_origin_plots_and_metric_legend_leaves_room_for_all_models(tmp_path):
    directory = _write_csvs(tmp_path)
    for method in ("vi", "mcmc"):
        table = pd.read_csv(directory / "smc.csv")
        table["inference_method"] = method
        table.to_csv(directory / f"{method}.csv", index=False)
    for path in directory.glob("*.csv"):
        pd.read_csv(path).iloc[:2].to_csv(path, index=False)
    data = _module().load_evaluation_directory(directory)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        follow_metric_time=False
    )
    plot = plotting.EvaluationPlot()
    plot.draw(data, 0, options, tuple(data.models))
    plot.figure.canvas.draw()
    assert plot.metric_axes[0].get_xlim() == (0, 1)
    renderer = plot.figure.canvas.get_renderer()
    for axis in (axis for axis in plot.metric_axes if axis.get_visible()):
        legend_bottom = axis.get_legend().get_window_extent(renderer).y0
        for line in axis.lines:
            if line.get_label().startswith("_"):
                continue
            points = axis.transData.transform(
                np.column_stack((line.get_xdata(), line.get_ydata()))
            )
            assert points[:, 1].max() < legend_bottom - 5
    plt.close(plot.figure)


@pytest.mark.parametrize(
    "key,value",
    [
        ("metric_window_width", 0),
        ("metric_window_width", np.nan),
        ("ship_view_span", -1),
        ("ship_view_span", np.inf),
    ],
)
def test_invalid_display_spans_are_rejected(key, value):
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions
    with pytest.raises(ValueError, match="greater than zero"):
        options(**{key: value})


class _Clock:
    def __init__(self):
        self.pending = {}
        self.delays = {}
        self.counter = 0

    def after(self, delay, callback):
        self.counter += 1
        self.pending[self.counter] = callback
        self.delays[self.counter] = delay
        return self.counter

    def after_cancel(self, handle):
        self.pending.pop(handle)
        self.delays.pop(handle)

    def tick(self):
        handle = next(iter(self.pending))
        self.delays.pop(handle)
        self.pending.pop(handle)()

    def update_idletasks(self):
        pass

    def destroy(self):
        self.destroyed = True


class _LoadControl:
    def __init__(self):
        self.properties = {}
        self.visible = False

    def configure(self, **kwargs):
        self.properties.update(kwargs)

    def bind(self, *args):
        pass

    def grid(self, **kwargs):
        self.visible = True

    def grid_remove(self):
        self.visible = False

    def tkraise(self):
        pass


def _prepare_loading_controls(app):
    from types import SimpleNamespace

    app._loading = False
    app._analysis_active = False
    app._load_worker = None
    app._load_poll_id = None
    app._closed = False
    app._plot_settings_dialog = None
    app._playback_settings_dialog = None
    app._help_window = None
    app._load_inputs = [_LoadControl()]
    app._source_inputs = []
    app._observation_inputs = []
    app.use_observations = SimpleNamespace(get=lambda: True)
    app.load_button = _LoadControl()
    app.placeholder = _LoadControl()


def _finish_loading(app):
    app._load_worker.thread.join(timeout=5)
    assert not app._load_worker.thread.is_alive()
    app.root.after_cancel(app._load_poll_id)
    app._load_poll_id = None
    app._poll_load()


@pytest.fixture
def loading_viewer(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = _Clock()
    app.options = gui.ViewerOptions()
    app.playback = app.navigation = app.data = None
    app.directory = SimpleNamespace(get=lambda: str(tmp_path))
    app.observations_csv = SimpleNamespace(get=lambda: "")
    app.status = SimpleNamespace(set=lambda value: setattr(app, "status_text", value))
    _prepare_loading_controls(app)
    jobs = []

    class PendingLoad:
        def __init__(self, *args, **kwargs):
            self.messages = []
            self.cancelled = False
            jobs.append(self)

        def take_messages(self):
            messages, self.messages = self.messages, []
            return messages

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(gui, "EvaluationLoader", PendingLoad, raising=False)
    return app, jobs


def test_loading_feedback_and_button_follow_predictor_states(loading_viewer):
    app, jobs = loading_viewer
    app.load_directory(show_error=False)
    assert app.data is None
    assert app.placeholder.visible
    assert app.status_text == "Preparing analysis …"
    assert app.load_button.properties["text"] == "Cancel analysis"
    assert app.load_button.properties["bg"] == "#f7d9d9"
    assert all(item.properties["state"] == "disabled" for item in app._load_inputs)
    app.load_directory()
    assert len(jobs) == 1
    jobs[0].messages.append(("progress", "Preparing metrics …"))
    app.root.tick()
    assert app.placeholder.properties["text"] == "Preparing metrics …"
    assert app.status_text == "Preparing metrics …"
    assert len(app.root.pending) == 1
    jobs[0].messages.append(("error", ValueError("Invalid CSV")))
    app._show_load_error = False
    app.root.tick()
    assert not app._loading
    assert app.status_text == "Invalid CSV"
    assert app.load_button.properties["text"] == "Start analysis"
    assert app.load_button.properties["bg"] == "#ffffff"
    assert all(item.properties["state"] == "normal" for item in app._load_inputs)
    assert not app.root.pending


def test_analysis_button_stays_active_until_cancelled_and_stops_playback(
    loading_viewer, tmp_path
):
    app, jobs = loading_viewer
    data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    app.data = data
    app._source_inputs = [_LoadControl() for _ in range(5)]
    app._observation_inputs = app._source_inputs[-2:]
    app._load_inputs.extend(app._source_inputs)
    frames = []
    app.playback = importlib.import_module("evaluation_viewer.session").Playback(
        app.root, len(data.origins), frames.append
    )
    app._apply_loaded_data = lambda loaded: None
    app.load_directory(show_error=False)
    jobs[0].messages.append(("ready", data))
    app.root.tick()
    assert app.load_button.properties["text"] == "Cancel analysis"
    assert app.load_button.properties["bg"] == "#f7d9d9"
    assert all(
        widget.properties["state"] == "disabled" for widget in app._source_inputs
    )
    assert app._load_inputs[0].properties["state"] == "normal"
    app.toggle_playback()
    assert app.playback.playing
    assert len(app.root.pending) == 1
    app.pause()
    assert app.load_button.properties["text"] == "Cancel analysis"
    assert all(
        widget.properties["state"] == "disabled" for widget in app._source_inputs
    )
    app.toggle_playback()
    app.load_button.properties["command"]()
    assert not app.playback.playing
    assert not app.root.pending
    assert not app._analysis_active
    assert app.load_button.properties["text"] == "Start analysis"
    assert app.load_button.properties["bg"] == "#ffffff"
    assert app.data is data
    assert all(widget.properties["state"] == "normal" for widget in app._source_inputs)
    app.toggle_playback()
    assert app.load_button.properties["text"] == "Cancel analysis"
    app.root.tick()
    assert not app.playback.playing
    assert app.playback.index == len(data.origins) - 1
    assert app.load_button.properties["text"] == "Cancel analysis"
    assert all(
        widget.properties["state"] == "disabled" for widget in app._source_inputs
    )
    app.load_button.properties["command"]()
    assert app.load_button.properties["text"] == "Start analysis"
    assert not app.root.pending


def test_observation_inputs_follow_the_toggle_and_loading_state(loading_viewer):
    from types import SimpleNamespace

    app, _ = loading_viewer
    checked = False
    app.use_observations = SimpleNamespace(get=lambda: checked)
    app._observation_inputs = [_LoadControl(), _LoadControl()]
    app._load_inputs.extend(app._observation_inputs)
    app._sync_load_controls()
    assert all(
        widget.properties["state"] == "disabled" for widget in app._observation_inputs
    )
    assert app._load_inputs[0].properties["state"] == "normal"
    checked = True
    app._sync_load_controls()
    assert all(widget.properties["state"] == "normal" for widget in app._load_inputs)
    app.load_directory(show_error=False)
    assert all(widget.properties["state"] == "disabled" for widget in app._load_inputs)
    app.cancel_analysis()
    assert all(widget.properties["state"] == "normal" for widget in app._load_inputs)
    checked = False
    app._sync_load_controls()
    assert all(
        widget.properties["state"] == "disabled" for widget in app._observation_inputs
    )


def test_cancelled_load_cannot_replace_data_and_can_be_restarted(loading_viewer):
    app, jobs = loading_viewer
    previous = app.data = object()
    app._set_status = lambda: None
    app.load_directory(show_error=False)
    app.cancel_analysis()
    assert jobs[0].cancelled
    assert app.data is previous
    assert not app.root.pending
    assert not app.placeholder.visible
    jobs[0].messages.append(("ready", object()))
    app.load_directory()
    received = []
    app._apply_loaded_data = received.append
    new_data = object()
    jobs[1].messages.append(("ready", new_data))
    app.root.tick()
    assert received == [new_data]
    assert not app._loading
    assert not app.root.pending


def test_closing_viewer_cancels_loading_and_its_poll_timer(loading_viewer):
    app, jobs = loading_viewer
    app.load_directory(show_error=False)
    app.close()
    assert jobs[0].cancelled
    assert not app.root.pending
    assert app.root.destroyed


def test_background_evaluation_load_reports_progress_and_returns_saved_data(tmp_path):
    session = importlib.import_module("evaluation_viewer.session")
    job = session.EvaluationLoader(_write_csvs(tmp_path))
    job.thread.join(timeout=5)
    assert not job.thread.is_alive()
    messages = job.take_messages()
    assert messages[0] == ("progress", "Preparing analysis …")
    assert messages[-1][0] == "ready"
    assert len(messages[-1][1].models) == 2
    assert any(
        kind == "progress" and "metrics" in value.lower() for kind, value in messages
    )


def test_background_evaluation_load_reports_file_errors(tmp_path):
    session = importlib.import_module("evaluation_viewer.session")
    job = session.EvaluationLoader(tmp_path / "missing")
    job.thread.join(timeout=5)
    assert not job.thread.is_alive()
    messages = job.take_messages()
    assert messages[-1][0] == "error"
    assert isinstance(messages[-1][1], (OSError, ValueError))
    assert not any(kind == "ready" for kind, _ in messages)


def test_cancelling_background_load_discards_data_before_preparing_metrics(
    tmp_path, monkeypatch
):
    from threading import Event

    session = importlib.import_module("evaluation_viewer.session")
    data_module = _module()
    started, resume = Event(), Event()

    def read(*args, **kwargs):
        started.set()
        assert resume.wait(timeout=5)
        return {"unused": pd.DataFrame()}

    monkeypatch.setattr(data_module.comparison, "read_model_comparison_directory", read)
    job = session.EvaluationLoader(tmp_path)
    try:
        assert started.wait(timeout=5)
        job.cancel()
    finally:
        resume.set()
        job.thread.join(timeout=5)
    assert not job.thread.is_alive()
    assert not any(kind in {"ready", "error"} for kind, _ in job.take_messages())


def test_playback_stops_at_last_origin_and_seeking_cancels_pending_timer():
    clock = _Clock()
    frames = []
    playback = importlib.import_module("evaluation_viewer.session").Playback(
        clock, 3, frames.append
    )
    playback.start()
    assert len(clock.pending) == 1
    clock.tick()
    assert playback.index == 1
    playback.seek(0)
    assert not playback.playing
    assert not clock.pending
    playback.start()
    clock.tick()
    clock.tick()
    assert frames[-1] == 2
    assert not playback.playing
    assert not clock.pending
    playback.start()
    assert playback.index == 0
    playback.close()
    assert not clock.pending


def test_playback_interval_changes_keep_the_frame_and_one_pending_timer():
    clock, frames = _Clock(), []
    playback = importlib.import_module("evaluation_viewer.session").Playback(
        clock, 3, frames.append, interval_ms=500
    )
    playback.start()
    previous_timer = next(iter(clock.pending))
    assert list(clock.delays.values()) == [500]
    playback.set_interval(125)
    assert playback.playing and playback.index == 0
    assert frames == [0]
    assert previous_timer not in clock.pending
    assert len(clock.pending) == 1
    assert list(clock.delays.values()) == [125]
    clock.tick()
    assert frames == [0, 1]
    assert list(clock.delays.values()) == [125]
    playback.pause()
    playback.set_interval(1000)
    assert not clock.pending and not playback.playing
    assert playback.index == 1
    playback.start()
    assert list(clock.delays.values()) == [1000]
    playback.close()


@pytest.mark.parametrize("interval", [0, -1, 1.5, True, np.inf, "100"])
def test_playback_rejects_invalid_timer_intervals(interval):
    playback = importlib.import_module("evaluation_viewer.session").Playback
    with pytest.raises(ValueError, match="interval"):
        playback(_Clock(), 2, lambda index: None, interval_ms=interval)


def test_predictor_style_controls_seek_without_feedback_during_playback_updates():
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    changes = []
    bar = plotting.PlaybackBar(
        on_seek=lambda value: changes.append(("seek", value)),
        on_play=lambda: changes.append(("play", True)),
        on_follow=lambda value: changes.append(("follow", value)),
        on_settings=lambda value: changes.append(("settings", value)),
    )
    try:
        assert not bar.slider.active
        bar.set_count(3)
        bar.show_index(2)
        assert changes == []
        assert bar.slider.valtext.get_text() == "3/3"
        bar.show_index(2, observation_count=7, maximum_observation_count=10)
        assert changes == []
        assert bar.slider.valtext.get_text() == "7/10"
        bar.slider.set_val(1)
        assert changes == [("seek", 1)]
        bar.follow_checkbox.set_active(0)
        assert changes[-1] == ("follow", False)
        bar.settings_checkbox.set_active(0)
        assert changes[-1] == ("settings", False)
        bar.set_settings_visible(True)
        bar.set_follow_ship(True)
        assert changes[-1] == ("settings", False)
        bar.set_language("de")
        bar.set_playing(True)
        assert bar.playback_button.label.get_text() == "Pause"
        assert bar.settings_checkbox.labels[0].get_text() == "Einstellungen anzeigen"
        bar.figure.canvas.draw()
    finally:
        plt.close(bar.figure)


def test_predictor_style_playback_button_and_single_origin_slider():
    from matplotlib.backend_bases import MouseEvent

    plotting = importlib.import_module("evaluation_viewer.plot_view")
    played = []
    bar = plotting.PlaybackBar(
        on_seek=lambda value: None,
        on_play=lambda: played.append(True),
        on_follow=lambda value: None,
        on_settings=lambda value: None,
    )
    try:
        bar.set_count(1)
        bar.show_index(0)
        assert not bar.slider.active
        assert bar.slider.valtext.get_text() == "1/1"
        bar.figure.canvas.draw()
        x, y = bar.playback_button.ax.transAxes.transform((0.5, 0.5))
        for event in ("button_press_event", "button_release_event"):
            bar.figure.canvas.callbacks.process(
                event, MouseEvent(event, bar.figure.canvas, x, y, button=1)
            )
        assert played == [True]
    finally:
        plt.close(bar.figure)


@pytest.mark.parametrize("invalid_observations", ["missing", "schema", "time_frame"])
def test_viewer_loads_selected_observations_and_retains_data_on_file_error(
    tmp_path, invalid_observations
):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    directory = _write_csvs(tmp_path / "forecasts")
    observations = _write_observations(tmp_path / "observations.csv")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = _Clock()
    app.options = importlib.import_module("evaluation_viewer.settings").ViewerOptions(
        playback_interval_seconds=0.75
    )
    app.directory = SimpleNamespace(get=lambda: str(directory))
    app.observations_csv = SimpleNamespace(get=lambda: str(observations))
    app.pause = lambda: None
    app.playback = None
    app.plot = object()
    app._build_sidebar = lambda: None
    counts, frames, errors = [], [], []
    app.navigation = SimpleNamespace(set_count=counts.append)
    app.toolbar = SimpleNamespace(update=lambda: None)
    app._frame = frames.append
    app.status = SimpleNamespace(
        set=errors.append, get=lambda: errors[-1] if errors else ""
    )
    _prepare_loading_controls(app)
    app.load_directory()
    _finish_loading(app)
    loaded = app.data
    assert app.selected_models == tuple(loaded.models)
    assert app.selected_trajectory_models == tuple(loaded.models)
    assert app.playback.interval_ms == 750
    np.testing.assert_allclose(loaded.observations.positions[1], [5.5, 0.5])
    assert counts == [2]
    assert frames == [0]
    invalid_path = tmp_path / "invalid_observations.csv"
    if invalid_observations == "schema":
        invalid_path.write_text("wrong,columns\n1,2\n", encoding="utf-8")
    elif invalid_observations == "time_frame":
        invalid_path.write_text("time,x,y\n0,1,2\n1,2,3\n", encoding="utf-8")
    app.observations_csv = SimpleNamespace(get=lambda: str(invalid_path))
    app.load_directory(show_error=False)
    _finish_loading(app)
    assert app.data is loaded
    assert frames == [0]
    assert errors
    app.use_observations = SimpleNamespace(get=lambda: False)
    app.load_directory(show_error=False)
    _finish_loading(app)
    without_observations = app.data
    assert without_observations is not loaded
    assert without_observations.observations is None
    assert app.observations_csv.get() == str(invalid_path)
    assert frames == [0, 0]
    for label, model in loaded.models.items():
        for metric, values in model.metrics.items():
            np.testing.assert_allclose(
                without_observations.models[label].metrics[metric], values
            )
    app.use_observations = SimpleNamespace(get=lambda: True)
    app.load_directory(show_error=False)
    _finish_loading(app)
    assert app.data is without_observations
    assert frames == [0, 0]


def test_viewer_opens_without_loading_or_creating_plots_until_requested(
    tmp_path, monkeypatch
):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    directory = _write_csvs(tmp_path / "forecasts")
    observations = _write_observations(tmp_path / "observations.csv")

    class Widget:
        def __init__(self, *args, value=None, **kwargs):
            self.value = value
            self.properties = kwargs

        def configure(self, **kwargs):
            self.properties.update(kwargs)

        def bind(self, *args):
            pass

        def tkraise(self):
            pass

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

        def grid(self, *args, **kwargs):
            pass

        def grid_remove(self):
            pass

        def columnconfigure(self, *args, **kwargs):
            pass

        def rowconfigure(self, *args, **kwargs):
            pass

    class Root(_Clock):
        def title(self, *args):
            pass

        def bind(self, *args, **kwargs):
            pass

        def protocol(self, *args):
            pass

    def forbidden(*args, **kwargs):
        pytest.fail("A plot canvas was created before clicking Start analysis.")

    def build_sidebar(app):
        app._load_inputs = []
        app.load_button = Widget()
        app.model_variables = {}
        app.trajectory_model_variables = {}
        app.metric_choices = {app.tr(value): key for key, value in gui.METRICS.items()}
        app.metric_variables = {
            key: Widget(value=app.tr(gui.METRICS[getattr(app.options, key)]))
            for key in ("top_metric", "bottom_metric")
        }

    for name in ("Frame", "Label", "StringVar", "BooleanVar"):
        monkeypatch.setattr(gui.tk, name, Widget)
    monkeypatch.setattr(gui.view, "configure_window", lambda root: None)
    monkeypatch.setattr(gui.view, "PredictorFigureCanvas", forbidden)
    monkeypatch.setattr(gui.EvaluationViewer, "_build_sidebar", build_sidebar)
    monkeypatch.setattr(gui.EvaluationViewer, "_build_menu", lambda self: None)
    original_read = pd.read_csv
    reads = []
    allowed = False

    def read(*args, **kwargs):
        assert allowed, "CSV data was read before the explicit load action."
        reads.append(args[0])
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", read)
    root = Root()
    app = gui.EvaluationViewer(root, input_dir=directory, observations_csv=observations)
    assert app.data is None
    assert app.plot is None
    assert not reads
    assert not root.pending
    assert app._apply_plot_options({"follow_ship": False, "metric_window_width": "120"})
    app._models_selected()
    app.set_language("de")
    app.settings_visible.set(False)
    app.toggle_settings()
    assert not app.options.follow_ship
    assert app.options.metric_window_width == 120.0
    assert app.placeholder.properties["text"] == app.tr(
        "Choose the input paths, then click Start analysis."
    )
    assert app.plot is None
    assert not reads
    assert not root.pending
    created, frames = [], []

    def create_plots():
        created.append(True)
        app.plot = object()
        app.navigation = SimpleNamespace(set_count=lambda count: None)
        app.toolbar = SimpleNamespace(update=lambda: None)

    app._create_plot_ui = create_plots
    app._frame = frames.append
    allowed = True
    app.directory.set(str(tmp_path / "missing"))
    app.load_directory(show_error=False)
    _finish_loading(app)
    assert app.data is None
    assert app.plot is None
    assert not created
    app.directory.set(str(directory))
    app.load_directory()
    _finish_loading(app)
    assert reads
    assert app.data.observations is not None
    assert created == [True]
    assert frames == [0]


@pytest.mark.parametrize("active", [False, True])
def test_file_selection_only_changes_paths_when_analysis_is_inactive(
    tmp_path, monkeypatch, active
):
    pytest.importorskip("tkinter")

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app._analysis_active = active
    app.root = object()
    app.options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    app.pause = lambda: None

    class Variable:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    app.directory = Variable(str(tmp_path))
    app.observations_csv = Variable("")
    loads = []
    app.load_directory = lambda: loads.append(True)

    def choose_directory(**kwargs):
        assert not active, "Opened a directory picker during active analysis."
        return str(tmp_path / "other")

    def choose_observations(**kwargs):
        assert not active, "Opened an observation picker during active analysis."
        return str(tmp_path / "observations.csv")

    monkeypatch.setattr(gui.filedialog, "askdirectory", choose_directory)
    monkeypatch.setattr(gui.filedialog, "askopenfilename", choose_observations)
    app.open_directory()
    app.open_observations()
    assert app.directory.get() == str(tmp_path if active else tmp_path / "other")
    assert app.observations_csv.get() == (
        "" if active else str(tmp_path / "observations.csv")
    )
    assert not loads


def test_metric_click_and_slider_seek_the_same_cached_origin(tmp_path):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app.data = _module().load_evaluation_directory(_write_csvs(tmp_path))
    app.plot = SimpleNamespace(metric_axes=(object(), object()))
    app.toolbar = SimpleNamespace(mode="")
    frames = []
    clock = _Clock()
    app.playback = importlib.import_module("evaluation_viewer.session").Playback(
        clock, 2, frames.append
    )
    app.playback.start()
    app._plot_click(
        SimpleNamespace(inaxes=app.plot.metric_axes[0], xdata=4.5, button=1)
    )
    assert frames[-1] == 1
    assert not clock.pending
    app._slider("0.0")
    assert frames[-1] == 0
    app.toolbar.mode = "pan/zoom"
    app._plot_click(
        SimpleNamespace(inaxes=app.plot.metric_axes[0], xdata=5.0, button=1)
    )
    assert frames[-1] == 0


def test_language_menu_callbacks_retain_menus_variables_and_sidebar_drafts(monkeypatch):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions

    class Variable:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    class Menu:
        def __init__(self, *args, **kwargs):
            self.entries = []
            self.destroyed = False

        def add_command(self, **options):
            self.entries.append(options)

        add_cascade = add_checkbutton = add_radiobutton = add_command

        def add_separator(self):
            self.entries.append({})

        def index(self, value):
            return len(self.entries) - 1 if value == "end" else value

        def entryconfigure(self, index, **options):
            self.entries[index].update(options)

        def entry(self, label):
            return next(entry for entry in self.entries if entry.get("label") == label)

        def invoke(self, label):
            entry = self.entry(label)
            entry["variable"].set(entry["value"])
            return entry["command"]()

        def destroy(self):
            self.destroyed = True

    monkeypatch.setattr(gui.tk, "Menu", Menu)
    monkeypatch.setattr(gui.tk, "StringVar", lambda parent, value: Variable(value))
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = _Clock()
    root_options = {}
    app.root.configure = lambda **options: root_options.update(options)
    app.root.after_idle = lambda callback: app.root.after(0, callback)
    _prepare_loading_controls(app)
    app.options = options(metric_window_width=120.0)
    app.settings_visible = Variable(True)
    app.pause = lambda: None
    app.playback = None
    app.navigation = SimpleNamespace(
        set_language=lambda language: None, set_follow_ship=lambda value: None
    )
    app.plot = SimpleNamespace(clear=lambda language: None)
    app.canvas = SimpleNamespace(draw_idle=lambda: None)

    def rebuild():
        app.model_variables = {"IMM": Variable(True)}
        app.trajectory_model_variables = {"IMM": Variable(False)}
        app.metric_choices = {app.tr("ADE"): "ade_m", app.tr("FDE"): "fde_m"}
        app.metric_variables = {"top_metric": Variable("ADE")}

    app._build_sidebar = rebuild
    rebuild()
    app._build_menu()
    menu = root_options["menu"]
    language_menu = menu.entry("Language")["menu"]
    language_variable = app.language_variable
    file_menu = menu.entry("File")["menu"]
    view_menu = menu.entry("View")["menu"]
    scale_menu = view_menu.entry("Metric Y axis")["menu"]
    scale_variable = app.metric_scale_variable
    assert scale_variable.get() == "linear"
    scale_menu.invoke("symlog")
    assert app.options.metric_y_scale == "symlog"
    assert "Settings" not in [entry.get("label") for entry in menu.entries]
    assert view_menu.entry("Playback…")["command"] == app.open_playback_settings
    coordinate_menu = view_menu.entry("Coordinate display")["menu"]
    coordinate_variable = app.coordinate_variable
    assert coordinate_variable.get() == app.options.coordinate_display_mode == "m"
    coordinate_menu.invoke("Local [km]")
    assert app.options.coordinate_display_mode == "km"
    app._analysis_active = True
    app._sync_load_controls()
    app.model_variables["IMM"].set(False)
    app.trajectory_model_variables["IMM"].set(True)
    app.metric_variables["top_metric"].set("FDE")
    for selection, language, headings in (
        ("Deutsch", "de", ["Datei", "Ansicht", "Sprache", "Hilfe"]),
        ("English", "en", ["File", "View", "Language", "Help"]),
    ) * 3:
        language_menu.invoke(selection)
        while app.root.pending:
            app.root.tick()
        assert root_options["menu"] is menu
        assert not menu.destroyed
        assert not language_menu.destroyed
        assert [entry["label"] for entry in menu.entries] == headings
        assert app.language_variable is language_variable
        assert language_variable.get() == language
        assert app.options.language == language
        assert (
            view_menu.entry(app.tr("Playback…"))["command"]
            == app.open_playback_settings
        )
        assert app.metric_scale_variable is scale_variable
        assert scale_variable.get() == app.options.metric_y_scale == "symlog"
        assert (
            menu.entry(app.tr("View"))["menu"].entry(app.tr("Metric Y axis"))["menu"]
            is scale_menu
        )
        assert app.coordinate_variable is coordinate_variable
        assert coordinate_variable.get() == app.options.coordinate_display_mode == "km"
        assert view_menu.entry(app.tr("Coordinate display"))["menu"] is coordinate_menu
        assert app.model_variables["IMM"].get() is False
        assert app.trajectory_model_variables["IMM"].get() is True
        assert app.metric_variables["top_metric"].get() == "FDE"
        assert app.options.metric_window_width == 120.0
        assert (
            file_menu.entry(app.tr("Open directory…")).get("state", "normal")
            == "disabled"
        )
        assert file_menu.entry(app.tr("Reload")).get("state", "normal") == "disabled"
        assert file_menu.entry(app.tr("Exit")).get("state", "normal") == "normal"
    app._analysis_active = False
    app._sync_load_controls()
    assert file_menu.entry("Open directory…").get("state", "normal") == "normal"
    assert file_menu.entry("Reload").get("state", "normal") == "normal"


@pytest.mark.parametrize("key", ["top_metric", "bottom_metric"])
def test_metric_selection_applies_immediately_without_committing_model_drafts(key):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app.options = gui.ViewerOptions()
    app.playback = SimpleNamespace(index=1)
    app.navigation = app.toolbar = None
    app.pause = lambda: None
    app.selected_models = ("IMM",)
    app.model_variables = {"IMM": SimpleNamespace(get=lambda: False)}
    app.metric_choices = {"FDE": "fde_m"}
    app.metric_variables = {key: SimpleNamespace(get=lambda: "FDE")}
    frames = []
    app._frame = frames.append
    app._metric_selected(key)
    assert getattr(app.options, key) == "fde_m"
    assert app.selected_models == ("IMM",)
    assert frames == [1]
    app._loading = True
    app.metric_choices = {"FDE": "rmse_m"}
    app._metric_selected(key)
    assert getattr(app.options, key) == "fde_m"
    assert frames == [1]


@pytest.mark.parametrize("playing", [False, True])
@pytest.mark.parametrize("key", ["top_metric", "bottom_metric"])
def test_metric_changes_keep_playback_state_origin_and_single_timer(playing, key):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app.options = gui.ViewerOptions()
    app.root = _Clock()
    frames = []
    app._frame = frames.append
    app.playback = importlib.import_module("evaluation_viewer.session").Playback(
        app.root, 4, app._frame
    )
    app.navigation = SimpleNamespace(
        set_playing=lambda value: None, set_follow_ship=lambda value: None
    )
    app.toolbar = SimpleNamespace(update=lambda: None)
    app.metric_choices = {"FDE": "fde_m"}
    app.metric_variables = {key: SimpleNamespace(get=lambda: "FDE")}
    app.playback.seek(1)
    if playing:
        app.playback.start()
    timers = tuple(app.root.pending)
    app._metric_selected(key)
    assert getattr(app.options, key) == "fde_m"
    assert app.playback.index == 1
    assert app.playback.playing is playing
    assert tuple(app.root.pending) == timers
    if playing:
        app.root.tick()
        assert app.playback.index == 2
        assert len(app.root.pending) == 1
    app.playback.close()


def test_model_selection_updates_immediately_and_keeps_at_least_one_model(monkeypatch):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app.root = object()
    app.data = object()
    app.options = gui.ViewerOptions()
    app.selected_models = ("IMM", "SMC")
    choices = {"IMM": True, "SMC": False}
    app.model_variables = {
        label: SimpleNamespace(
            get=lambda label=label: choices[label],
            set=lambda value, label=label: choices.__setitem__(label, value),
        )
        for label in choices
    }
    refreshed, errors = [], []
    app._refresh_plots = lambda: refreshed.append(app.selected_models)
    monkeypatch.setattr(
        gui.messagebox, "showerror", lambda *args, **kwargs: errors.append(args)
    )
    app._models_selected()
    assert app.selected_models == ("IMM",)
    assert refreshed == [("IMM",)]
    choices["IMM"] = False
    app._models_selected()
    assert app.selected_models == ("IMM",)
    assert choices == {"IMM": True, "SMC": False}
    assert refreshed == [("IMM",)]
    assert errors


@pytest.mark.parametrize("trajectory", [False, True])
@pytest.mark.parametrize("playing", [False, True])
def test_model_columns_apply_independently_without_pausing(trajectory, playing):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = _Clock()
    app._loading = False
    app.data = object()
    app.options = gui.ViewerOptions()
    app.selected_models = app.selected_trajectory_models = ("IMM", "SMC")
    app.model_variables = {
        "IMM": SimpleNamespace(get=lambda: True),
        "SMC": SimpleNamespace(get=lambda: False),
    }
    app.trajectory_model_variables = {
        "IMM": SimpleNamespace(get=lambda: False),
        "SMC": SimpleNamespace(get=lambda: True),
    }
    frames = []
    app._frame = frames.append
    app.navigation = SimpleNamespace(set_follow_ship=lambda value: None)
    app.playback = importlib.import_module("evaluation_viewer.session").Playback(
        app.root, 4, app._frame
    )
    app.playback.seek(1)
    if playing:
        app.playback.start()
    timers = tuple(app.root.pending)
    app._models_selected(trajectory=trajectory)
    assert app.selected_models == (("IMM", "SMC") if trajectory else ("IMM",))
    assert app.selected_trajectory_models == (
        ("SMC",) if trajectory else ("IMM", "SMC")
    )
    assert frames[-1] == 1
    assert app.playback.index == 1
    assert app.playback.playing is playing
    assert tuple(app.root.pending) == timers
    if trajectory:
        app.trajectory_model_variables["SMC"] = SimpleNamespace(get=lambda: False)
        app._models_selected(trajectory=True)
        assert app.selected_trajectory_models == ()
        assert app.selected_models == ("IMM", "SMC")
    if playing:
        app.root.tick()
        assert app.playback.index == 2
        assert len(app.root.pending) == 1
    app.playback.close()


@pytest.mark.parametrize("language", ["en", "de"])
def test_model_choices_use_two_checkbox_columns_with_independent_callbacks(
    monkeypatch, language
):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    widgets = []

    class Widget:
        def __init__(self, parent=None, **options):
            self.options = options
            self.position = {}
            widgets.append(self)

        def grid(self, **position):
            self.position = position

    class Variable:
        def __init__(self, parent, value):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    monkeypatch.setattr(gui.tk, "Label", Widget)
    monkeypatch.setattr(gui.tk, "Checkbutton", Widget)
    monkeypatch.setattr(gui.tk, "BooleanVar", Variable)
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = object()
    app.options = gui.ViewerOptions(language=language)
    app.data = SimpleNamespace(models={"IMM": None, "Bayesian CTRV (SMC)": None})
    app.plot = importlib.import_module("evaluation_viewer.plot_view").EvaluationPlot
    app.selected_models = app.selected_trajectory_models = tuple(app.data.models)
    app._load_inputs = []
    calls = []
    app._models_selected = lambda *, trajectory=False: calls.append(trajectory)
    app._build_model_choices(SimpleNamespace(columnconfigure=lambda *a, **k: None))
    headers = [widget.options["text"] for widget in widgets[:3]]
    assert headers == (
        ["Modell", "Metrik", "Trajektorie"]
        if language == "de"
        else ["Model", "Metric", "Trajectory"]
    )
    checkboxes = [widget for widget in widgets if "variable" in widget.options]
    assert [widget.position["column"] for widget in checkboxes] == [1, 2, 1, 2]
    assert [widget.position["row"] for widget in checkboxes] == [1, 1, 2, 2]
    assert all(widget.options["variable"].get() for widget in checkboxes)
    assert len(app._load_inputs) == 4
    for widget in checkboxes:
        widget.options["command"]()
    assert calls == [False, True, False, True]


@pytest.fixture
def running_viewer_with_dialog_widgets(monkeypatch):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app.root = _Clock()
    app.root.winfo_rootx = app.root.winfo_rooty = lambda: 0
    app.root.winfo_width = lambda: 1400
    app.root.winfo_height = lambda: 700
    app.options = gui.ViewerOptions()
    app.navigation = MagicMock()
    app.toolbar = None
    app.data = app.plot = None
    _prepare_loading_controls(app)
    app._plot_settings_dialog = None
    frames = []
    app._frame = frames.append
    app.playback = importlib.import_module("evaluation_viewer.session").Playback(
        app.root, 4, app._frame
    )
    app.playback.seek(1)
    app.playback.start()
    dialog = MagicMock()
    dialog.winfo_exists.return_value = True
    dialog.winfo_reqwidth.return_value = 650
    dialog.winfo_reqheight.return_value = 450
    dialog.destroy.side_effect = lambda: setattr(
        dialog.winfo_exists, "return_value", False
    )
    monkeypatch.setattr(gui.tk, "Toplevel", MagicMock(return_value=dialog))
    for name in ("Frame", "Label", "LabelFrame", "Checkbutton"):
        monkeypatch.setattr(gui.tk, name, MagicMock())
    monkeypatch.setattr(gui.ttk, "Entry", MagicMock())
    for name in ("StringVar", "BooleanVar"):
        monkeypatch.setattr(
            gui.tk, name, lambda master, value: SimpleNamespace(get=lambda: value)
        )
    monkeypatch.setattr(gui.view, "create_styled_button", MagicMock())
    return app, dialog, gui


@pytest.mark.parametrize("opener", ["open_plot_settings", "open_playback_settings"])
def test_settings_are_nonmodal_reused_and_close_with_the_main_window(
    running_viewer_with_dialog_widgets, opener
):
    app, dialog, gui = running_viewer_with_dialog_widgets
    timers = tuple(app.root.pending)
    open_dialog = getattr(app, opener)
    assert open_dialog() is dialog
    dialog.grab_set.assert_not_called()
    assert app.playback.playing
    assert tuple(app.root.pending) == timers
    assert open_dialog() is dialog
    assert gui.tk.Toplevel.call_count == 1
    dialog.lift.assert_called_once()
    app.close()
    dialog.destroy.assert_called_once()
    assert not app.root.pending
    assert app.root.destroyed


@pytest.mark.parametrize("follow", [False, True])
def test_follow_ship_toggle_keeps_playback_and_its_timer(
    running_viewer_with_dialog_widgets, follow
):
    app, _, _ = running_viewer_with_dialog_widgets
    app.options = replace(app.options, follow_ship=not follow)
    timers = tuple(app.root.pending)
    app.set_follow_ship(follow)
    assert app.options.follow_ship is follow
    assert app.playback.playing
    assert app.playback.index == 1
    assert tuple(app.root.pending) == timers
    app.root.tick()
    assert app.playback.index == 2
    assert len(app.root.pending) == 1
    app.playback.close()


def test_applying_plot_display_options_keeps_playback_running(
    running_viewer_with_dialog_widgets,
):
    app, _, _ = running_viewer_with_dialog_widgets
    timers = tuple(app.root.pending)
    assert app._apply_plot_options({"show_trajectory_legend": False})
    assert not app.options.show_trajectory_legend
    assert app.playback.playing
    assert tuple(app.root.pending) == timers
    app.playback.close()


@pytest.mark.parametrize(
    "method,field,variable,active,inactive,invalid",
    [
        (
            "_metric_scale_selected",
            "metric_y_scale",
            "metric_scale_variable",
            "symlog",
            "linear",
            "log",
        ),
        (
            "set_coordinate_display_mode",
            "coordinate_display_mode",
            "coordinate_variable",
            "km",
            "m",
            "gps",
        ),
    ],
)
def test_view_display_choices_apply_without_pausing_and_restore_invalid_choices(
    running_viewer_with_dialog_widgets,
    monkeypatch,
    method,
    field,
    variable,
    active,
    inactive,
    invalid,
):
    from types import SimpleNamespace

    app, _, gui = running_viewer_with_dialog_widgets
    choices = []
    setattr(app, variable, SimpleNamespace(set=choices.append))
    select = getattr(app, method)
    timers = tuple(app.root.pending)
    assert select(active)
    assert getattr(app.options, field) == active
    assert app.playback.playing and app.playback.index == 1
    assert tuple(app.root.pending) == timers
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    assert not select(invalid)
    assert getattr(app.options, field) == active
    assert choices == [active, active] and errors
    app._loading = True
    assert not select(inactive)
    assert getattr(app.options, field) == active
    assert choices[-1] == active
    app._loading = False
    assert select(inactive)
    assert getattr(app.options, field) == inactive
    assert app.playback.playing and tuple(app.root.pending) == timers
    app.playback.close()


def test_playback_settings_apply_live_and_preserve_invalid_drafts(
    running_viewer_with_dialog_widgets, monkeypatch
):
    app, _, gui = running_viewer_with_dialog_widgets
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    previous_timer = next(iter(app.root.pending))
    assert app._apply_playback_options({"playback_interval_seconds": "0.75"})
    assert app.options.playback_interval_seconds == 0.75
    assert app.playback.interval_ms == 750
    assert app.playback.playing and app.playback.index == 1
    assert len(app.root.pending) == 1
    assert previous_timer not in app.root.pending
    assert list(app.root.delays.values()) == [750]
    applied = app.options
    for value in ("0", "nan", "abc", "0.0001"):
        assert not app._apply_playback_options({"playback_interval_seconds": value})
        assert app.options is applied
        assert app.playback.playing and app.playback.index == 1
        assert list(app.root.delays.values()) == [750]
    assert len(errors) == 4
    app.root.tick()
    assert app.playback.index == 2
    app.playback.close()


def test_help_is_reused_without_pausing_and_closes_with_the_viewer(
    running_viewer_with_dialog_widgets, monkeypatch
):
    app, _, gui = running_viewer_with_dialog_widgets

    class HelpWindow:
        def __init__(self, parent, *, language, on_close):
            self.language = language
            self.exists = True
            self.on_close = on_close

        def winfo_exists(self):
            return self.exists

        def lift(self):
            pass

        def focus_set(self):
            pass

        def close(self):
            self.exists = False
            self.on_close()

    monkeypatch.setattr(gui, "EvaluationHelpWindow", HelpWindow, raising=False)
    timers = tuple(app.root.pending)
    window = app.show_help()
    assert window.language == "en"
    assert app.show_help() is window
    assert tuple(app.root.pending) == timers
    assert app.playback.playing
    window.close()
    assert app._help_window is None
    window = app.show_help()
    app.close()
    assert not window.exists
    assert app.root.destroyed and not app.root.pending


def test_plot_settings_apply_validated_values_without_applying_sidebar_drafts(
    monkeypatch,
):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    app._loading = False
    app.root = object()
    app.options = gui.ViewerOptions()
    app.playback = SimpleNamespace(index=1)
    app.pause = lambda: None
    app.selected_models = ("IMM",)
    app.model_variables = {"IMM": SimpleNamespace(get=lambda: False)}
    app.metric_variables = {"top_metric": SimpleNamespace(get=lambda: "FDE")}
    following, frames = [], []
    app.navigation = SimpleNamespace(set_follow_ship=following.append)
    app.toolbar = SimpleNamespace(update=lambda: None)
    app._frame = frames.append
    layouts = []
    app._build_sidebar = lambda: layouts.append(app.options.single_metric_layout)
    errors = []
    monkeypatch.setattr(
        gui.messagebox, "showerror", lambda *args, **kwargs: errors.append(args)
    )
    values = {
        "single_metric_layout": False,
        "follow_metric_time": True,
        "metric_window_width": "120",
        "follow_ship": False,
        "ship_view_span": "200",
        "show_trajectory_legend": False,
        "show_metric_legend": False,
    }
    assert app._apply_plot_options(values)
    assert not app.options.single_metric_layout
    assert layouts == [False]
    assert app.options.follow_metric_time
    assert app.options.metric_window_width == 120.0
    assert app.options.ship_view_span == 200.0
    assert not app.options.show_trajectory_legend
    assert not app.options.show_metric_legend
    assert following == [False]
    assert frames == [1]
    assert app.selected_models == ("IMM",)
    assert app.options.top_metric == "ade_m"
    previous = app.options
    assert not app._apply_plot_options({**values, "metric_window_width": "0"})
    assert app.options is previous
    assert frames == [1]
    assert layouts == [False]
    assert errors


@pytest.mark.parametrize(
    "widget_class", ["Checkbutton", "TCheckbutton", "TButton", "Radiobutton", "TScale"]
)
def test_keyboard_shortcuts_do_not_intercept_sidebar_controls(widget_class):
    pytest.importorskip("tkinter")
    from types import SimpleNamespace

    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer.__new__(gui.EvaluationViewer)
    actions = []
    app.toggle_playback = lambda: actions.append("play")
    event = SimpleNamespace(
        widget=SimpleNamespace(winfo_class=lambda: widget_class), keysym="space"
    )
    app._keyboard(event)
    assert not actions


def test_real_tk_viewer_loads_and_applies_settings_when_a_display_is_available(
    tmp_path,
):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display unavailable: {error}")
    root.withdraw()
    gui = importlib.import_module("evaluation_viewer.gui")
    app = gui.EvaluationViewer(
        root,
        input_dir=_write_csvs(tmp_path / "forecasts"),
        observations_csv=_write_observations(tmp_path / "observations.csv"),
    )
    menu = app._menu
    language_variable = app.language_variable
    callbacks = {
        source: (entry_menu, index)
        for entry_menu, index, source in app._menu_label_entries
        if source in {"English", "Deutsch"}
    }
    errors = []
    root.report_callback_exception = lambda *error: errors.append(error)
    try:
        root.update()
        assert app.data is None
        assert app.plot is None
        for selection, language in (("Deutsch", "de"), ("English", "en")) * 3:
            entry_menu, index = callbacks[selection]
            entry_menu.invoke(index)
            root.update_idletasks()
            assert not errors
            assert root.winfo_exists()
            assert menu.winfo_exists() and entry_menu.winfo_exists()
            assert app._menu is menu
            assert app.language_variable is language_variable
            assert app.options.language == language
        app.load_directory()
        _finish_loading(app)
        root.update()
        assert app.data is not None
        assert app.data.observations is not None
        help_window = app.show_help()
        root.update_idletasks()
        assert help_window.winfo_exists()
        assert help_window._form.body.winfo_children()
        assert app.show_help() is help_window
        help_window.close()
        assert app._help_window is None
        choices = [
            child
            for section in app._form.body.winfo_children()
            for child in section.winfo_children()
            if isinstance(child, gui.ttk.Combobox)
        ]
        choices[0].set("FDE")
        choices[0].event_generate("<<ComboboxSelected>>")
        root.update()
        assert app.options.top_metric == "fde_m"
        assert not any(
            isinstance(child, tk.Label)
            and str(child.cget("textvariable")) == str(app.status)
            for child in app._form.body.winfo_children()
        )
        app.step(1)
        assert app.playback.index == 1
        entry_menu, index = callbacks["Deutsch"]
        entry_menu.invoke(index)
        root.update_idletasks()
        assert not errors
        assert root.winfo_exists()
        assert app._menu is menu
        assert app.plot.metric_axes[0].get_ylabel() == "FDE [m]"
        assert not app.options.follow_metric_time
        second_metric = app.options.bottom_metric
        assert app._apply_plot_options({"single_metric_layout": True})
        choices = [
            child
            for section in app._form.body.winfo_children()
            for child in section.winfo_children()
            if isinstance(child, gui.ttk.Combobox)
        ]
        assert len(choices) == 1
        assert app.options.bottom_metric == second_metric
        choices[0].set("RMSE")
        choices[0].event_generate("<<ComboboxSelected>>")
        root.update()
        assert app.options.top_metric == "rmse_m"
        assert app._apply_plot_options({"single_metric_layout": False})
        choices = [
            child
            for section in app._form.body.winfo_children()
            for child in section.winfo_children()
            if isinstance(child, gui.ttk.Combobox)
        ]
        assert len(choices) == 2
        assert app.options.bottom_metric == second_metric
        previous = app.options
        dialog = app.open_plot_settings()
        root.update()

        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)

        sections = [
            section.cget("text")
            for section in descendants(dialog)
            if isinstance(section, tk.LabelFrame)
        ]
        assert sections == [
            "Allgemein",
            "Trajektorie",
            "Plot-Aufteilung",
            "Metrik-Zeitachse",
        ]
        checkboxes = [
            widget.cget("text")
            for widget in descendants(dialog)
            if isinstance(widget, tk.Checkbutton)
        ]
        assert app.tr("Follow ship") not in checkboxes
        assert {
            app.tr("Show trajectory legend"),
            app.tr("Show metric legend"),
            app.tr("Show reference trajectory"),
            app.tr("Show reference points"),
            app.tr("Show reference forecast segment"),
            app.tr("Show observations through N"),
            app.tr("Show current position"),
        }.issubset(checkboxes)
        dialog.destroy()
        assert app.options is previous
    finally:
        app.close()


def test_stored_results_preview_when_explicitly_requested(tmp_path):
    directory = os.environ.get("EVALUATION_VIEWER_INPUT_DIR")
    if not directory:
        pytest.skip(
            "Set EVALUATION_VIEWER_INPUT_DIR to validate existing saved results."
        )
    data = _module().load_evaluation_directory(directory)
    plotting = importlib.import_module("evaluation_viewer.plot_view")
    options = importlib.import_module("evaluation_viewer.settings").ViewerOptions()
    plot = plotting.EvaluationPlot()
    try:
        for index in (0, len(data.origins) - 1, data.nearest_index(900)):
            plot.draw(data, index, options, tuple(data.models))
            lines = {line.get_label(): line for line in plot.trajectory_axis.lines}
            for label in data.models:
                assert len(lines[label].get_xydata()) == data.prediction_counts[index]
            plot.figure.canvas.draw()
        student_metric = "mean_student_t_negative_log_predictive_density"
        if student_metric in data.available_metrics:
            plot.draw(
                data,
                0,
                replace(
                    options,
                    top_metric=student_metric,
                    metric_y_scale="symlog",
                    coordinate_display_mode="km",
                ),
                tuple(data.models),
            )
            plot.figure.canvas.draw()
            lines = {line.get_label(): line for line in plot.metric_axes[0].lines}
            for label, model in data.models.items():
                np.testing.assert_allclose(
                    lines[label].get_ydata(), model.metrics[student_metric]
                )
        output = tmp_path / "evaluation_viewer_preview.png"
        plot.figure.savefig(output, dpi=130)
        assert output.stat().st_size > 1000
        print(f"Preview: {output}")
    finally:
        plt.close(plot.figure)
