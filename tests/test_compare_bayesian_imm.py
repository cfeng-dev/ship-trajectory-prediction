"""CSV-only comparison of matched Bayesian CTRV and IMM forecasts."""

import runpy
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import bayestraj.validation.bayesian_ctrv_evaluation as evaluation
from bayestraj.validation import comparison, runtime_plotting

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/model_comparison/compare_bayesian_ctrv_imm.py"
MODEL_CSVS = (
    ("IMM_CSV", "imm", "IMM"),
    ("BAYESIAN_SMC_CSV", "smc", "Bayesian CTRV (SMC)"),
    ("BAYESIAN_VI_CSV", "vi", "Bayesian CTRV (VI)"),
    ("BAYESIAN_MCMC_CSV", "mcmc", "Bayesian CTRV (MCMC)"),
)
MODEL_DISPLAY_ORDER = [label for _, _, label in MODEL_CSVS]
PLOT_MODEL_LABELS = {
    "en": MODEL_DISPLAY_ORDER,
    "de": [
        "IMM",
        "Bayessches CTRV (SMC)",
        "Bayessches CTRV (VI)",
        "Bayessches CTRV (MCMC)",
    ],
}
METRIC_ORDER = [
    "ade_m",
    "fde_m",
    "rmse_m",
    "energy_score_m",
    "mean_negative_log_predictive_density",
    "joint_coverage_50",
    "joint_coverage_90",
    "fit_runtime_seconds",
]
STUDENT_T_NLPD_COLUMN = "student_t_negative_log_predictive_density"
DUAL_NLPD_METRIC_ORDER = [
    *METRIC_ORDER[:5],
    "mean_student_t_negative_log_predictive_density",
    *METRIC_ORDER[5:],
]
CURVE_PLOT_INDICES = (0, 1, 2, 3, 4, 7)
DUAL_NLPD_CURVE_PLOT_INDICES = (0, 1, 2, 3, 4, 5, 8)
METRIC_AXIS_LABELS = ["ADE [m]", "FDE [m]", "RMSE [m]", "ES [m]", "NLPD", "Runtime [s]"]
METRIC_NAMES = [
    "Average Displacement Error",
    "Final Displacement Error",
    "Root Mean Squared Error",
    "Energy Score",
    "Negative Log Predictive Density",
    "Runtime",
]
PLOT_TEXT = {
    "en": {
        "title": "Model comparison",
        "time": "Time [s]",
        "runtime": "Runtime",
        "mean": "Mean",
        "coverage": "Coverage [%]",
        "nominal": "Nominal {percent}%",
    },
    "de": {
        "title": "Modellvergleich",
        "time": "Zeit [s]",
        "runtime": "Laufzeit",
        "mean": "Mittelwert",
        "coverage": "Coverage [%]",
        "nominal": "Sollwert: {percent}%",
    },
}


def _table(model):
    errors = [3.0, 4.0, 5.0, 12.0] if model == "bayesian" else [6.0, 8.0, 8.0, 15.0]
    origin = np.array([100.0, 100.0, 120.0, 120.0])
    horizons = np.array([2.5, 5.0, 2.5, 5.0])
    actual_x = np.array([10.0, 12.0, 20.0, 22.0])
    return pd.DataFrame(
        {
            "window_index": [0, 0, 1, 1] if model == "bayesian" else [10, 10, 20, 20],
            "forecast_origin_seconds": origin,
            "horizon_step": [1, 2, 1, 2],
            "horizon_seconds": horizons,
            "prediction_count": 2,
            "x_actual": actual_x,
            "y_actual": 0.0,
            "x_median": actual_x + errors,
            "y_median": 0.0,
            "x_mean": actual_x + errors,
            "y_mean": 0.0,
            "position_error_m": errors,
            "energy_score_m": np.array([2.0, 4.0, 6.0, 10.0]) + (model == "imm"),
            "log_predictive_density": np.array([-1.0, -3.0, -5.0, -7.0])
            - (model == "imm"),
            STUDENT_T_NLPD_COLUMN: np.array([0.5, 1.5, 2.5, 3.5]) + (model == "imm"),
            "fit_runtime_seconds": [0.01, 0.01, 0.02, 0.02]
            if model == "bayesian"
            else [0.002, 0.002, 0.004, 0.004],
            "inference_method": "smc" if model == "bayesian" else "imm",
            "model_variant": model,
            "joint_covered_50": [True, False, False, True]
            if model == "bayesian"
            else [False, False, True, False],
            "joint_covered_90": [True, True, False, True]
            if model == "bayesian"
            else [True, False, True, True],
        }
    )


def _write_model_csvs(directory):
    paths = {}
    for index, (variable, method, _label) in enumerate(MODEL_CSVS):
        table = _table("imm" if method == "imm" else "bayesian")
        table["inference_method"] = method
        if method != "imm":
            table["position_error_m"] += index - 1
            table["x_median"] = table["x_actual"] + table["position_error_m"]
            table["x_mean"] = table["x_actual"] + table["position_error_m"]
        # Labels must come from the configured variable, not the filename.
        path = directory / f"run_{index}.csv"
        table.to_csv(path, index=False)
        paths[variable] = path
    return paths


def _smc_table(particles=100, fractions=(0.5, 0.25)):
    table = _table("bayesian")
    table["negative_log_predictive_density"] = -table.pop("log_predictive_density")
    table["particle_count"] = particles
    table["particle_effective_sample_size"] = particles * np.repeat(fractions, 2)
    table["particle_resample_count"] = [1, 1, 3, 3]
    return table


@pytest.mark.parametrize("plot_language", ["de", "en"])
@pytest.mark.parametrize("metric_y_scale", ["linear", "symlog"])
def test_model_comparison_plots_both_saved_nlpd_distributions(
    tmp_path, plot_language, metric_y_scale
):
    models = comparison.read_model_comparison_csvs(_write_model_csvs(tmp_path))
    originals = {name: table.copy(deep=True) for name, table in models.items()}
    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        show=False,
        show_mean_lines=False,
        show_summary_table=True,
        show_student_t_nlpd=True,
        plot_language=plot_language,
        metric_y_scale=metric_y_scale,
        output_dir=tmp_path / "plots",
    )
    try:
        assert summary["metric"].tolist() == DUAL_NLPD_METRIC_ORDER
        assert len(figures) == 10
        gaussian, student_t = figures[4][1], figures[5][1]
        gaussian_label = "NLPD (Gauß)" if plot_language == "de" else "NLPD (Gaussian)"
        assert gaussian.get_ylabel() == gaussian_label
        assert student_t.get_ylabel() == "NLPD (Student-t, ν=5)"
        assert gaussian_label in figures[4][0]._suptitle.get_text()
        assert "Student-t, ν=5" in figures[5][0]._suptitle.get_text()
        assert gaussian.get_yscale() == student_t.get_yscale() == metric_y_scale
        np.testing.assert_allclose(gaussian.lines[1].get_ydata(), [2, 6])
        np.testing.assert_allclose(student_t.lines[1].get_ydata(), [1, 3])
        indexed = summary.set_index("metric")
        assert (
            indexed.loc["mean_negative_log_predictive_density", "Bayesian CTRV (SMC)"]
            == 4
        )
        assert (
            indexed.loc[
                "mean_student_t_negative_log_predictive_density", "Bayesian CTRV (SMC)"
            ]
            == 2
        )
        for left, right in zip(gaussian.lines, student_t.lines, strict=True):
            assert left.get_label() == right.get_label()
            assert left.get_color() == right.get_color()
            np.testing.assert_array_equal(left.get_xdata(), right.get_xdata())
        cells = figures[-1][1].tables[0].get_celld()
        assert "Student-t" in cells[0, 6].get_text().get_text()
        assert "ν=5" in cells[0, 6].get_text().get_text()
        figures[-1][0].canvas.draw()
        renderer = figures[-1][0].canvas.get_renderer()
        for cell in cells.values():
            box = cell.get_window_extent(renderer)
            label = cell.get_text().get_window_extent(renderer)
            assert box.contains(label.x0, label.y0)
            assert box.contains(label.x1, label.y1)
        assert {path.name for path in (tmp_path / "plots").iterdir()} == {
            *(f"{metric}.png" for metric in DUAL_NLPD_METRIC_ORDER),
            "metrics_summary.png",
        }
        for name, table in models.items():
            pd.testing.assert_frame_equal(table, originals[name])
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize("value", [None, np.nan, np.inf, "invalid"])
def test_script_requires_complete_student_t_scores_before_plotting(
    tmp_path, monkeypatch, value
):
    paths = _write_model_csvs(tmp_path)
    path = paths["IMM_CSV"]
    table = pd.read_csv(path)
    if value is None:
        table = table.drop(columns=STUDENT_T_NLPD_COLUMN)
    else:
        table[STUDENT_T_NLPD_COLUMN] = value
    table.to_csv(path, index=False)
    namespace = runpy.run_path(SCRIPT)["main"].__globals__
    monkeypatch.setitem(namespace, "INPUT_DIR", tmp_path)
    monkeypatch.setattr(
        plt, "subplots", lambda **kwargs: pytest.fail("Validate scores before plotting")
    )
    with pytest.raises(
        SystemExit, match="Student-t.*student_t_negative_log_predictive_density"
    ):
        namespace["main"]()


def test_script_can_compare_legacy_csvs_with_student_t_plot_disabled(
    tmp_path, monkeypatch
):
    paths = _write_model_csvs(tmp_path)
    for path in paths.values():
        pd.read_csv(path).drop(columns=STUDENT_T_NLPD_COLUMN).to_csv(path, index=False)
    namespace = runpy.run_path(SCRIPT)["main"].__globals__
    monkeypatch.setitem(namespace, "INPUT_DIR", tmp_path)
    monkeypatch.setitem(namespace, "SHOW_STUDENT_T_NLPD", False)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    previous = set(plt.get_fignums())
    try:
        summary = namespace["main"]()
        assert summary["metric"].tolist() == METRIC_ORDER
        assert len(shown) == 9
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


def test_model_comparison_omits_smc_diagnostic_plots(tmp_path):
    imm = _table("imm")
    imm["negative_log_predictive_density"] = -imm.pop("log_predictive_density")
    models = {"SMC": _smc_table(), "IMM": imm}
    original = {name: table.copy(deep=True) for name, table in models.items()}
    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        show=False,
        output_dir=tmp_path,
        show_mean_lines=False,
        metric_y_scale="symlog",
    )
    try:
        assert summary["metric"].tolist() == METRIC_ORDER
        assert len(figures) == 8
        assert {path.name for path in tmp_path.iterdir()} == {
            f"{metric}.png" for metric in METRIC_ORDER
        }
        for name, table in models.items():
            pd.testing.assert_frame_equal(table, original[name])
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize(
    "field, values",
    [
        ("particle_effective_sample_size", [150.0] * 4),
        ("particle_count", [0] * 4),
        ("particle_resample_count", [3, 3, 1, 1]),
        ("particle_resample_count", [1.5] * 4),
        ("particle_effective_sample_size_fraction", [0.9] * 4),
        ("particle_effective_sample_size", [1.0, 2.0, 3.0, 3.0]),
    ],
)
def test_smc_diagnostics_reject_invalid_or_inconsistent_values_before_plotting(
    monkeypatch, field, values
):
    table = _smc_table()
    table[field] = values
    monkeypatch.setattr(
        plt, "subplots", lambda **kwargs: pytest.fail("Must validate first")
    )
    with pytest.raises(ValueError, match="particle_"):
        runtime_plotting.plot_bayesian_ctrv_rolling_diagnostics(table)


@pytest.mark.parametrize("figure_size", [(10, 6), (16, 8)])
def test_rolling_evaluation_includes_smc_diagnostic_plots(
    monkeypatch, tmp_path, figure_size
):
    shown = []

    def show_ready():
        figure = plt.gcf()
        assert not figure.stale
        shown.append(figure)

    monkeypatch.setattr(plt, "show", show_ready)
    monkeypatch.setattr(
        runtime_plotting,
        "RUNTIME_PLOT_STYLE",
        replace(runtime_plotting.RUNTIME_PLOT_STYLE, speed_figure_size=figure_size),
    )
    predictions = _smc_table(fractions=(0.5, 1.0))
    original = predictions.copy(deep=True)
    figures = runtime_plotting.plot_bayesian_ctrv_rolling_diagnostics(predictions)
    try:
        assert len(figures) == 8
        assert shown == [figure for figure, _ in figures]
        np.testing.assert_allclose(figures[-2][1].lines[0].get_ydata(), [50, 100])
        np.testing.assert_allclose(figures[-1][1].lines[0].get_ydata(), [1, 3])
        for index, (figure, axis) in enumerate(figures[-2:]):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            legend = axis.get_legend().get_window_extent(renderer)
            bounds = axis.get_window_extent(renderer)
            assert bounds.contains(legend.x0, legend.y0)
            assert bounds.contains(legend.x1, legend.y1)
            assert legend.x1 > bounds.x1 - renderer.points_to_pixels(12)
            points = axis.transData.transform(axis.lines[0].get_xydata())
            assert np.max(points[:, 1]) + renderer.points_to_pixels(6) < legend.y0
            assert axis.get_ylim()[0] == 0
            figure.savefig(tmp_path / f"smc_diagnostic_{index}.png", dpi=100)
        assert np.max(figures[-2][1].get_yticks()) <= 100
        pd.testing.assert_frame_equal(predictions, original)
    finally:
        for figure, _ in figures:
            plt.close(figure)


def test_smc_diagnostics_preserve_missing_estimates():
    table = _smc_table()
    table.loc[table["window_index"].eq(1), "particle_effective_sample_size"] = np.nan
    values = runtime_plotting._smc_diagnostic_series(table)
    np.testing.assert_allclose(
        values["particle_effective_sample_size_fraction"], [0.5, np.nan]
    )
    table["particle_count"] = np.nan
    values = runtime_plotting._smc_diagnostic_series(table)
    assert values["particle_effective_sample_size_fraction"].isna().all()


def _configure_pair(monkeypatch, namespace, bayesian_csv, imm_csv):
    assert bayesian_csv.parent == imm_csv.parent
    monkeypatch.setitem(namespace, "INPUT_DIR", bayesian_csv.parent)


def test_directory_comparison_detects_models_from_contents_and_skips_other_files(
    tmp_path,
):
    paths = _write_model_csvs(tmp_path)
    pd.DataFrame({"ade_m": [1.0]}).to_csv(tmp_path / "summary.csv", index=False)
    pd.DataFrame({"time": [1], "x": [2], "y": [3]}).to_csv(
        tmp_path / "measurements.csv", index=False
    )
    (tmp_path / "run_associations.csv").write_text("not a forecast", encoding="utf-8")
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    _table("imm").to_csv(nested / "ignored.csv", index=False)
    originals = {
        path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()
    }

    models = comparison.read_model_comparison_directory(tmp_path)

    assert list(models) == MODEL_DISPLAY_ORDER
    for _variable, method, label in MODEL_CSVS:
        assert models[label]["inference_method"].unique().tolist() == [method]
    assert len(models) == len(paths)
    assert {path: path.read_bytes() for path in originals} == originals


def test_directory_comparison_keeps_multiple_window_sizes_and_duplicate_runs(tmp_path):
    _table("imm").to_csv(tmp_path / "reference.CSV", index=False)
    for filename, count in [("a.csv", 10), ("b.csv", 7), ("c.csv", 7)]:
        table = _table("bayesian").assign(
            inference_method="mcmc", configured_observation_count=count
        )
        table.to_csv(tmp_path / filename, index=False)

    models = comparison.read_model_comparison_directory(tmp_path)

    assert list(models) == [
        "IMM",
        "Bayesian CTRV (MCMC, T=7) [b.csv]",
        "Bayesian CTRV (MCMC, T=7) [c.csv]",
        "Bayesian CTRV (MCMC, T=10)",
    ]
    assert len(models) == 4


def test_directory_comparison_derives_model_fields_and_defaults_to_mean(
    tmp_path,
):
    paths = _write_model_csvs(tmp_path)
    for path in paths.values():
        table = pd.read_csv(path)
        table["position_error_m"] *= 2
        table["x_mean"] = table["x_actual"] + table["position_error_m"]
        table["y_mean"] = table["y_actual"]
        table = table.drop(columns="model_variant")
        table.to_csv(path, index=False)

    models = comparison.read_model_comparison_directory(tmp_path)

    assert list(models) == MODEL_DISPLAY_ORDER
    assert all(comparison._point_estimate_name(table) == "mean" for table in models.values())


@pytest.mark.parametrize("problem", ["missing", "file", "empty", "one_forecast"])
def test_directory_comparison_requires_a_directory_and_two_forecasts(tmp_path, problem):
    directory = tmp_path
    if problem == "missing":
        directory = tmp_path / "absent"
    elif problem == "file":
        directory = tmp_path / "file.csv"
        _table("imm").to_csv(directory, index=False)
    elif problem == "one_forecast":
        _table("imm").to_csv(tmp_path / "imm.csv", index=False)
    message = "directory" if problem in {"missing", "file"} else "at least two"

    with pytest.raises(ValueError, match=message):
        comparison.read_model_comparison_directory(directory)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("missing_column", "position_error_m"),
        ("method", "inference_method"),
        ("window_count", "configured_observation_count"),
    ],
)
def test_directory_comparison_reports_invalid_forecasts_with_the_filename(
    tmp_path, problem, message
):
    _table("imm").to_csv(tmp_path / "imm.csv", index=False)
    table = _table("bayesian")
    if problem == "missing_column":
        table = table.drop(columns="position_error_m")
    elif problem == "method":
        table["inference_method"] = "unsupported"
    elif problem == "window_count":
        table["inference_method"] = "vi"
        table["configured_observation_count"] = [4, 4, 5, 5]
    table.to_csv(tmp_path / "broken.csv", index=False)

    with pytest.raises(ValueError, match=rf"broken.csv.*{message}"):
        comparison.read_model_comparison_directory(tmp_path)


@pytest.mark.parametrize("problem", ["reference", "horizon", "incomplete", "no_common"])
def test_directory_comparison_preserves_forecast_alignment_checks(tmp_path, problem):
    _table("imm").to_csv(tmp_path / "imm.csv", index=False)
    table = _table("bayesian")
    if problem == "reference":
        table["x_actual"] += 1
        table["x_median"] += 1
    elif problem == "horizon":
        table["horizon_seconds"] += 0.25
    elif problem == "incomplete":
        table = table[table["horizon_step"] == 1].assign(prediction_count=1)
    else:
        table["forecast_origin_seconds"] += 1
    table.to_csv(tmp_path / "bayesian.csv", index=False)

    with pytest.raises(ValueError, match="reference|horizon|common"):
        comparison.read_model_comparison_directory(tmp_path)


def test_directory_comparison_aligns_one_global_intersection(tmp_path):
    paths = _write_model_csvs(tmp_path)
    table = pd.read_csv(paths["BAYESIAN_VI_CSV"]).iloc[2:]
    table.to_csv(paths["BAYESIAN_VI_CSV"], index=False)

    with pytest.warns(UserWarning, match="omitted|unmatched"):
        models = comparison.read_model_comparison_directory(tmp_path)

    assert all(
        table["forecast_origin_seconds"].tolist() == [120, 120]
        for table in models.values()
    )


@pytest.mark.parametrize("plot_language", ["de", "en"])
def test_directory_variants_have_distinct_colors_and_single_window_labels(
    tmp_path, plot_language
):
    for count in (4, 10):
        _table("bayesian").assign(
            inference_method="vi", configured_observation_count=count
        ).to_csv(tmp_path / f"vi_{count}.csv", index=False)
    _table("imm").to_csv(tmp_path / "imm.csv", index=False)
    models = comparison.read_model_comparison_directory(tmp_path)

    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        show=False,
        show_mean_lines=False,
        show_summary_table=True,
        plot_language=plot_language,
    )

    try:
        assert list(summary) == ["metric", *models, "preferred"]
        lines = figures[0][1].lines
        labels = [line.get_label() for line in lines]
        assert [label.count("T=") for label in labels] == [0, 1, 1]
        assert "T=4" in labels[1] and "T=10" in labels[2]
        assert len({line.get_color() for line in lines}) == 3
        bar_colors = [bar.get_facecolor() for bar in figures[5][1].patches]
        assert len(set(bar_colors)) == 3
        cells = figures[-1][1].tables[0]
        assert cells[2, 0].get_text().get_text().count("T=") == 1
        assert cells[3, 0].get_text().get_text().count("T=") == 1
    finally:
        for figure, _axis in figures:
            plt.close(figure)


def test_named_csvs_load_all_supported_methods_without_modifying_files(tmp_path):
    paths = _write_model_csvs(tmp_path)
    originals = {key: path.read_bytes() for key, path in paths.items()}

    models = comparison.read_model_comparison_csvs(paths)

    assert list(comparison.MODEL_CSV_SPECS) == list(paths)
    assert list(models) == MODEL_DISPLAY_ORDER
    for variable, method, label in MODEL_CSVS:
        assert models[label]["inference_method"].unique().tolist() == [method]
        assert paths[variable].read_bytes() == originals[variable]


@pytest.mark.parametrize("plot_language", ["de", "en"])
def test_configured_window_sizes_appear_in_curves_coverage_and_summary(
    tmp_path, plot_language
):
    paths = _write_model_csvs(tmp_path)
    for variable, path in paths.items():
        table = pd.read_csv(path)
        table["observation_count"] = [2, 2, 2, 2]
        table["configured_observation_count"] = {
            "BAYESIAN_VI_CSV": 5,
            "BAYESIAN_MCMC_CSV": 3,
        }.get(variable, 99)
        table.to_csv(path, index=False)
    models = comparison.read_model_comparison_csvs(paths)
    expected = [
        label.replace("(VI)", "(VI, T=5)").replace("(MCMC)", "(MCMC, T=3)")
        for label in PLOT_MODEL_LABELS[plot_language]
    ]
    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        show=False,
        show_summary_table=True,
        plot_language=plot_language,
        output_dir=tmp_path / "plots",
    )
    try:
        assert [line.get_label() for line in figures[0][1].lines[::2]] == expected
        assert all("T=" in line.get_label() for line in figures[0][1].lines[-4:])
        for _, axis in figures[5:7]:
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                label.replace(" (", "\n(") for label in expected
            ]
        figure, axis = figures[-1]
        cells = axis.tables[0].get_celld()
        for row, label in enumerate(expected, start=1):
            assert cells[row, 0].get_text().get_text() == label.replace(" (", "\n(")
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for cell in cells.values():
            bounds = cell.get_window_extent(renderer)
            text_bounds = cell.get_text().get_window_extent(renderer)
            assert bounds.contains(text_bounds.x0, text_bounds.y0)
            assert bounds.contains(text_bounds.x1, text_bounds.y1)
        assert list(summary) == ["metric", *MODEL_DISPLAY_ORDER, "preferred"]
        assert summary.set_index("metric").loc["ade_m", "Bayesian CTRV (VI)"] == 7.0
        note = (
            "T: maximale Anzahl der Zeitschritte im Beobachtungsfenster von MCMC und VI."
            if plot_language == "de"
            else "T: maximum number of time steps in the observation window of MCMC and VI."
        )
        for figure, axis in figures:
            captions = [text for text in figure.texts if note in text.get_text()]
            assert len(captions) == 1
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            caption_box = captions[0].get_window_extent(renderer)
            assert figure.bbox.contains(caption_box.x0, caption_box.y0)
            assert figure.bbox.contains(caption_box.x1, caption_box.y1)
            if axis.axison:
                for text in [axis.xaxis.label, *axis.get_xticklabels()]:
                    if text.get_text():
                        assert text.get_window_extent(renderer).y0 > caption_box.y1 + 2
            else:
                for cell in axis.tables[0].get_celld().values():
                    assert cell.get_window_extent(renderer).y0 > caption_box.y1 + 2
        assert (tmp_path / "plots/ade_m.png").is_file()
        assert (tmp_path / "plots/metrics_summary.png").is_file()
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize("method", ["vi", "mcmc"])
@pytest.mark.parametrize("missing", [False, True])
def test_legacy_csvs_do_not_infer_window_limits_from_observed_counts(method, missing):
    table = _table("bayesian").assign(inference_method=method, observation_count=2)
    if not missing:
        table["configured_observation_count"] = np.nan
    table, imm = comparison.prepare_comparison(table, _table("imm"))
    models = {"IMM": imm, f"Bayesian CTRV ({method.upper()})": table}
    _, figures = runtime_plotting.plot_model_comparison(models, show=False)
    try:
        assert figures[0][1].lines[2].get_label() == f"Bayesian CTRV ({method.upper()})"
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize(
    "counts", [[3, 3, 5, 5], [3, 3, np.nan, 3], [2.5] * 4, [0] * 4, [np.inf] * 4]
)
def test_invalid_configured_window_sizes_do_not_produce_misleading_labels(counts):
    table = _table("bayesian").assign(
        inference_method="vi", configured_observation_count=counts
    )
    table, imm = comparison.prepare_comparison(table, _table("imm"))
    previous_figures = set(plt.get_fignums())
    try:
        with pytest.raises(ValueError, match="configured_observation_count"):
            runtime_plotting.plot_model_comparison(
                {"IMM": imm, "Bayesian CTRV (VI)": table}, show=False
            )
    finally:
        for number in set(plt.get_fignums()) - previous_figures:
            plt.close(number)


@pytest.mark.parametrize("plot_language", ["de", "en"])
def test_coverage_legend_stays_above_bars_and_percent_labels(tmp_path, plot_language):
    models = comparison.read_model_comparison_csvs(_write_model_csvs(tmp_path))
    models["Bayesian CTRV (MCMC)"]["joint_covered_90"] = True
    _, figures = runtime_plotting.plot_model_comparison(
        models, show=False, plot_language=plot_language
    )
    try:
        for figure, axis in figures[5:7]:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            legend_box = axis.get_legend().get_window_extent(renderer)
            plot_box = axis.get_window_extent(renderer)
            title_box = figure._suptitle.get_window_extent(renderer)
            assert plot_box.contains(legend_box.x0, legend_box.y0)
            assert plot_box.contains(legend_box.x1, legend_box.y1)
            assert legend_box.y1 < title_box.y0
            assert figure.bbox.contains(legend_box.x0, legend_box.y0)
            assert figure.bbox.contains(legend_box.x1, legend_box.y1)
            for artist in [*axis.patches, *axis.texts]:
                assert artist.get_window_extent(renderer).y1 + 2 < legend_box.y0
            lower, upper = axis.get_ylim()
            assert lower == 0.0 and upper > 100.0
            np.testing.assert_array_equal(axis.get_yticks(), [0, 20, 40, 60, 80, 100])
        assert figures[6][1].texts[-1].get_text() == "100.0%"
    finally:
        for figure, _ in figures:
            plt.close(figure)


def test_named_comparison_supports_bayesian_only_subsets_and_none_paths(tmp_path):
    paths = _write_model_csvs(tmp_path)
    paths.update(IMM_CSV=None, BAYESIAN_MCMC_CSV=None)

    models = comparison.read_model_comparison_csvs(paths)

    assert list(models) == ["Bayesian CTRV (SMC)", "Bayesian CTRV (VI)"]


@pytest.mark.parametrize("enabled", [0, 1])
def test_named_comparison_requires_at_least_two_models_before_reading(
    tmp_path, enabled
):
    paths = {
        variable: tmp_path / "missing.csv" if index < enabled else None
        for index, (variable, _, _) in enumerate(MODEL_CSVS)
    }
    with pytest.raises(ValueError, match="at least two"):
        comparison.read_model_comparison_csvs(paths)


def test_named_comparison_rejects_metadata_that_disagrees_with_the_variable(tmp_path):
    paths = _write_model_csvs(tmp_path)
    paths["BAYESIAN_SMC_CSV"] = paths["BAYESIAN_VI_CSV"]

    with pytest.raises(ValueError, match="BAYESIAN_SMC_CSV.*smc"):
        comparison.read_model_comparison_csvs(paths)


def test_named_comparison_uses_one_global_intersection_for_all_models(tmp_path):
    paths = _write_model_csvs(tmp_path)
    vi = pd.read_csv(paths["BAYESIAN_VI_CSV"]).iloc[2:]
    vi.to_csv(paths["BAYESIAN_VI_CSV"], index=False)

    with pytest.warns(UserWarning, match="omitted|unmatched"):
        models = comparison.read_model_comparison_csvs(paths)

    assert all(
        table["forecast_origin_seconds"].tolist() == [120, 120]
        for table in models.values()
    )


def test_named_comparison_rejects_pairwise_overlap_without_a_global_cohort(tmp_path):
    paths = _write_model_csvs(tmp_path)
    for variable, rows in (
        ("BAYESIAN_SMC_CSV", slice(0, 2)),
        ("BAYESIAN_VI_CSV", slice(2, 4)),
    ):
        table = pd.read_csv(paths[variable]).iloc[rows]
        table.to_csv(paths[variable], index=False)

    with pytest.raises(ValueError, match="common"):
        comparison.read_model_comparison_csvs(paths)


@pytest.mark.parametrize("problem", ["reference", "horizon", "incomplete"])
def test_named_comparison_checks_the_last_model_as_well_as_the_first_pair(
    tmp_path, problem
):
    paths = _write_model_csvs(tmp_path)
    path = paths["BAYESIAN_MCMC_CSV"]
    table = pd.read_csv(path)
    if problem == "reference":
        table["x_actual"] += 1.0
        table["x_median"] += 1.0
    elif problem == "horizon":
        table["horizon_seconds"] += 0.25
    else:
        table = table[table["horizon_step"] == 1].copy()
        table["prediction_count"] = 1
    table.to_csv(path, index=False)

    with pytest.raises(ValueError, match="reference|horizon"):
        comparison.read_model_comparison_csvs(paths)


@pytest.mark.parametrize("show_mean_lines", [False, True])
@pytest.mark.parametrize("metric_y_scale", ["linear", "symlog"])
@pytest.mark.parametrize("plot_language", ["de", "en"])
def test_all_models_share_eight_plots_and_keep_their_labels_and_colors(
    tmp_path, show_mean_lines, metric_y_scale, plot_language
):
    paths = _write_model_csvs(tmp_path)
    models = comparison.read_model_comparison_csvs(paths)
    labels = list(models)
    display_labels = PLOT_MODEL_LABELS[plot_language]
    text = PLOT_TEXT[plot_language]
    output_dir = tmp_path / "plots"
    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        show=False,
        output_dir=output_dir,
        show_mean_lines=show_mean_lines,
        metric_y_scale=metric_y_scale,
        plot_language=plot_language,
    )
    try:
        assert len(figures) == 8
        assert summary["metric"].tolist() == METRIC_ORDER
        curve_figures = [figures[index] for index in CURVE_PLOT_INDICES]
        assert [axis.get_ylabel() for _, axis in figures] == [
            *METRIC_AXIS_LABELS[:-1],
            "Coverage [%]",
            "Coverage [%]",
            f"{text['runtime']} [s]",
        ]
        assert [axis.get_ylabel() for _, axis in curve_figures] == [
            *METRIC_AXIS_LABELS[:-1],
            f"{text['runtime']} [s]",
        ]
        assert list(summary) == ["metric", *labels, "preferred"]
        indexed = summary.set_index("metric")
        assert indexed.loc["ade_m", labels].tolist() == [9.25, 6.0, 7.0, 8.0]
        metric_names = [*METRIC_NAMES[:-1], text["runtime"]]
        for (figure, axis), metric_name in zip(
            curve_figures, metric_names, strict=True
        ):
            assert figure._suptitle.get_text() == f"{text['title']} ({metric_name})"
            assert axis.get_xlabel() == text["time"]
            curves = axis.lines[:: 2 if show_mean_lines else 1]
            assert [line.get_label() for line in curves] == display_labels
            assert len({line.get_color() for line in curves}) == len(labels)
            np.testing.assert_array_equal(curves[0].get_xdata(), [0, 20])
        for (figure, axis), nominal in zip(figures[5:7], (50, 90), strict=True):
            assert (
                figure._suptitle.get_text()
                == f"{text['title']} (Joint {nominal}% Coverage)"
            )
            assert len(axis.patches) == len(labels)
            lower, upper = axis.get_ylim()
            assert lower == 0.0 and upper > 100.0
            np.testing.assert_array_equal(axis.get_yticks(), [0, 20, 40, 60, 80, 100])
            assert axis.lines[0].get_label() == text["nominal"].format(percent=nominal)
            assert axis.get_ylabel() == text["coverage"].format(percent=nominal)
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                label.replace(" (", "\n(") for label in display_labels
            ]
        for figure, axis in figures:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            legend = axis.get_legend()
            legend_box = legend.get_window_extent(renderer)
            plot_box = axis.get_window_extent(renderer)
            figure_box = figure.get_window_extent(renderer)
            assert plot_box.x0 <= legend_box.x0 <= legend_box.x1 <= plot_box.x1
            assert plot_box.y0 <= legend_box.y0 <= legend_box.y1 <= plot_box.y1
            assert figure_box.y0 <= legend_box.y0 <= legend_box.y1 <= figure_box.y1
            for line in axis.lines:
                points = line.get_transform().transform(line.get_path().vertices)
                assert np.max(points[:, 1]) + 2 < legend_box.y0
            text_boxes = [
                text.get_window_extent(renderer) for text in legend.get_texts()
            ]
            np.testing.assert_allclose([box.x0 for box in text_boxes], text_boxes[0].x0)
            assert np.all(np.diff([box.y0 for box in text_boxes]) < 0)
            assert (
                plot_box.width
                >= 0.75
                * runtime_plotting.RUNTIME_PLOT_STYLE.speed_figure_size[0]
                * figure.dpi
            )
        assert len(list(output_dir.glob("*.png"))) == 8
        print(f"COMPARISON_PREVIEW={output_dir / 'ade_m.png'}")
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize("show_points", [False, True])
@pytest.mark.parametrize("show_mean_lines", [False, True])
@pytest.mark.parametrize("metric_y_scale", ["linear", "symlog"])
@pytest.mark.parametrize("plot_language", ["de", "en"])
def test_script_compares_configured_csvs_without_running_models_or_writing_outputs(
    tmp_path, monkeypatch, show_points, show_mean_lines, metric_y_scale, plot_language
):
    from bayestraj.validation import imm_workflow

    paths = _write_model_csvs(tmp_path)
    originals = {path: path.read_bytes() for path in paths.values()}
    model_labels = MODEL_DISPLAY_ORDER
    display_labels = PLOT_MODEL_LABELS[plot_language]
    namespace = runpy.run_path(SCRIPT)["main"].__globals__
    assert namespace["PLOT_LANGUAGE"] == "de"
    assert namespace["SHOW_STUDENT_T_NLPD"] is True
    monkeypatch.setitem(namespace, "INPUT_DIR", tmp_path)
    monkeypatch.setitem(namespace, "SHOW_POINTS", show_points)
    monkeypatch.setitem(namespace, "SHOW_MEAN_LINES", show_mean_lines)
    monkeypatch.setitem(namespace, "METRIC_Y_SCALE", metric_y_scale)
    monkeypatch.setitem(namespace, "PLOT_LANGUAGE", plot_language)

    def forbidden(*args, **kwargs):
        pytest.fail("CSV comparison must not run inference")

    monkeypatch.setattr(evaluation.workflow, "run_bayesian_ctrv_evaluation", forbidden)
    monkeypatch.setattr(imm_workflow, "run_imm_evaluation", forbidden)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    previous = set(plt.get_fignums())
    try:
        summary = namespace["main"]()

        assert len(shown) == 10
        assert summary["metric"].tolist() == DUAL_NLPD_METRIC_ORDER
        curve_figures = [shown[index] for index in DUAL_NLPD_CURVE_PLOT_INDICES]
        assert all(
            figure.axes[0].get_yscale() == metric_y_scale for figure in curve_figures
        )
        assert list(summary) == [
            "metric",
            *model_labels,
            "preferred",
        ]
        assert summary.set_index("metric").loc["ade_m", model_labels].tolist() == [
            9.25,
            6.0,
            7.0,
            8.0,
        ]
        gaussian_label = "NLPD (Gauß)" if plot_language == "de" else "NLPD (Gaussian)"
        metric_names = [
            *METRIC_NAMES[:4],
            gaussian_label,
            "NLPD (Student-t, ν=5)",
            PLOT_TEXT[plot_language]["runtime"],
        ]
        for figure, metric_name in zip(curve_figures, metric_names, strict=True):
            axis = figure.axes[0]
            assert figure._suptitle.get_text() == (
                f"{PLOT_TEXT[plot_language]['title']} ({metric_name})"
            )
            assert axis.get_xlabel() == PLOT_TEXT[plot_language]["time"]
            lower, upper = axis.get_ylim()
            assert lower <= 0 <= upper
            assert 0 in axis.get_yticks()
            curves = [line for line in axis.lines if line.get_label() in display_labels]
            assert [line.get_label() for line in curves] == display_labels
            assert all(
                line.get_marker() == ("o" if show_points else "None") for line in curves
            )
            means = [line for line in axis.lines if line.get_linestyle() == "--"]
            assert len(means) == (len(model_labels) if show_mean_lines else 0)
            legend = [text.get_text() for text in axis.get_legend().get_texts()]
            mean_label = PLOT_TEXT[plot_language]["mean"] + " ="
            assert any(mean_label in text for text in legend) == show_mean_lines
        for figure, nominal in zip(shown[6:8], (50, 90), strict=True):
            axis = figure.axes[0]
            assert len(axis.patches) == len(model_labels)
            assert len(axis.lines) == 1
            assert axis.get_yscale() == "linear"
            np.testing.assert_allclose(axis.lines[0].get_ydata(), nominal)
        table = shown[9].axes[0].tables[0]
        assert [
            table[row, 0].get_text().get_text()
            for row in range(1, len(model_labels) + 1)
        ] == [label.replace(" (", "\n(") for label in display_labels]
        assert table[1, 1].get_text().get_text() == "9.250"
        assert table[1, 7].get_text().get_text() == "25.0%"
        assert set(tmp_path.iterdir()) == set(paths.values())
        assert {path: path.read_bytes() for path in paths.values()} == originals
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


@pytest.mark.parametrize("plot_language", ["de", "en"])
@pytest.mark.parametrize("model_count", [2, len(MODEL_CSVS)])
def test_summary_table_preserves_values_and_fits_labels_inside_export(
    tmp_path, plot_language, model_count
):
    paths = _write_model_csvs(tmp_path)
    models = comparison.read_model_comparison_csvs(paths)
    models = dict(list(models.items())[:model_count])
    previous = set(plt.get_fignums())
    try:
        summary, figures = runtime_plotting.plot_model_comparison(
            models,
            show=False,
            show_summary_table=True,
            plot_language=plot_language,
            output_dir=tmp_path / "plots",
        )
        assert len(figures) == 9
        assert summary["metric"].tolist() == METRIC_ORDER
        figure, axis = figures[-1]
        assert not axis.axison
        table = axis.tables[0]
        cells = table.get_celld()
        assert len(cells) == 9 * (model_count + 1)
        assert cells[0, 0].get_text().get_text() == (
            "Modell" if plot_language == "de" else "Model"
        )
        assert figure._suptitle.get_text() == (
            "Modellvergleich (Metrikübersicht)"
            if plot_language == "de"
            else "Model comparison (Metric summary)"
        )
        assert cells[0, 8].get_text().get_text() == (
            "Laufzeit\n[s]" if plot_language == "de" else "Runtime\n[s]"
        )
        assert cells[1, 1].get_text().get_text() == "9.250"
        assert cells[1, 8].get_text().get_text() == "0.003"
        assert cells[1, 6].get_text().get_text() == "25.0%"
        assert cells[1, 7].get_text().get_text() == "75.0%"
        assert list(summary.columns) == ["metric", *models, "preferred"]
        for row, name in enumerate(models, start=1):
            assert cells[row, 0].get_text().get_text() == (
                PLOT_MODEL_LABELS[plot_language][row - 1].replace(" (", "\n(")
            )
            for column, (metric, value) in enumerate(
                zip(summary["metric"], summary[name], strict=True), start=1
            ):
                assert cells[row, column].get_text().get_text() == (
                    f"{value:.1%}"
                    if metric.startswith("joint_coverage_")
                    else f"{value:.3f}"
                )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for cell in cells.values():
            cell_box = cell.get_window_extent(renderer)
            text_box = cell.get_text().get_window_extent(renderer)
            assert figure.bbox.contains(cell_box.x0, cell_box.y0)
            assert figure.bbox.contains(cell_box.x1, cell_box.y1)
            assert cell_box.contains(text_box.x0, text_box.y0)
            assert cell_box.contains(text_box.x1, text_box.y1)
        assert (tmp_path / "plots/metrics_summary.png").stat().st_size > 0
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


@pytest.mark.parametrize("plot_language", ["de", "en"])
@pytest.mark.parametrize("transpose", [False, True])
def test_summary_table_bolds_best_metrics_and_coverage_calibration(
    plot_language, transpose
):
    summary = pd.DataFrame(
        {
            "metric": [
                "rmse_m",
                "mean_negative_log_predictive_density",
                "ade_m",
                "fde_m",
                "energy_score_m",
                "fit_runtime_seconds",
                "joint_coverage_50",
                "joint_coverage_90",
            ],
            "A": [3.0, -1.0, 1.0, 3.0, 2.0, 0.0109, 0.60, 0.99],
            "B": [2.0, -3.0, 1.0, 4.0, 2.0, 0.0111, 0.40, 0.85],
            "C": [np.nan, -2.0, 2.0, 1.0, 2.0, 0.0200, 0.90, 0.95],
            "preferred": ["lower"] * 6 + ["near 50%", "near 90%"],
        }
    )
    original = summary.copy(deep=True)
    figure, axis = runtime_plotting._plot_comparison_summary_table(
        summary,
        ["A", "B", "C"],
        text=runtime_plotting.COMPARISON_PLOT_TEXT[plot_language],
        title=None,
        transpose=transpose,
    )
    try:
        cells = axis.tables[0].get_celld()
        expected_best = [{2}, {2}, {1, 2}, {3}, {1, 2, 3}, {1}, {1, 2}, {2, 3}]
        for row, expected in enumerate(expected_best, start=1):
            assert {
                column
                for column in (1, 2, 3)
                if cells[(column, row) if transpose else (row, column)]
                .get_text()
                .get_weight()
                == "bold"
            } == expected
            if not transpose:
                assert cells[row, 0].get_text().get_weight() == "normal"
        # Rank the original values even when displayed values round identically.
        assert cells[(1, 6) if transpose else (6, 1)].get_text().get_text() == "0.011"
        assert cells[(2, 6) if transpose else (6, 2)].get_text().get_text() == "0.011"
        pd.testing.assert_frame_equal(summary, original)
    finally:
        plt.close(figure)


def test_symlog_metrics_keep_negative_zero_and_extreme_scores_visible(tmp_path):
    bayesian, imm = _table("bayesian"), _table("imm")
    bayesian["log_predictive_density"] = [2.0, 2.0, 0.0, 0.0]
    imm["log_predictive_density"] = [-5.0, -5.0, -3800.0, -3800.0]
    imm["fit_runtime_seconds"] = [0.002, 0.002, 10000.0, 10000.0]
    left, right = comparison.prepare_comparison(bayesian, imm)
    originals = [table.copy(deep=True) for table in (left, right)]
    summary, figures = runtime_plotting.plot_model_comparison(
        {"SMC": left, "IMM": right}, show=False, metric_y_scale="symlog"
    )
    try:
        figure, axis = figures[4]
        assert axis.get_yscale() == "symlog"
        assert axis.get_ylabel() == "NLPD"
        assert all("(symlog)" not in ax.get_ylabel() for _, ax in figures)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [-2.0, 0.0])
        np.testing.assert_array_equal(axis.lines[2].get_ydata(), [5.0, 3800.0])
        indexed = summary.set_index("metric")
        assert indexed.loc["mean_negative_log_predictive_density", "SMC"] == -1.0
        assert indexed.loc["mean_negative_log_predictive_density", "IMM"] == 1902.5
        figure.canvas.draw()
        typical_pixels = axis.transData.transform([[0, 0], [0, 5]])[:, 1]
        assert typical_pixels[1] - typical_pixels[0] > 20
        lower, upper = axis.get_ylim()
        assert lower <= -2.0 and upper >= 3800.0
        assert all(
            figures[index][1].get_yscale() == "symlog" for index in CURVE_PLOT_INDICES
        )
        assert all(ax.get_yscale() == "linear" for _, ax in figures[5:7])
        runtime_figure, runtime_axis = figures[7]
        runtime_figure.canvas.draw()
        runtime_pixels = runtime_axis.transData.transform([[0, 0], [0, 0.002]])[:, 1]
        assert runtime_pixels[1] - runtime_pixels[0] > 10
        np.testing.assert_array_equal(
            runtime_axis.lines[2].get_ydata(), [0.002, 10000.0]
        )
        figure.savefig(tmp_path / "nlpd_symlog.png", dpi=120)
        for table, original in zip((left, right), originals, strict=True):
            pd.testing.assert_frame_equal(table, original)
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize("metric_y_scale", ["linear", "symlog"])
def test_zero_axis_reference_preserves_negative_density_scores(metric_y_scale):
    bayesian, imm = _table("bayesian"), _table("imm")
    bayesian["log_predictive_density"] = [2.0, 2.0, 6.0, 6.0]
    imm["log_predictive_density"] = [3.0, 3.0, 7.0, 7.0]
    left, right = comparison.prepare_comparison(bayesian, imm)
    _, figures = runtime_plotting.plot_model_comparison(
        {"SMC": left, "IMM": right}, show=False, metric_y_scale=metric_y_scale
    )
    try:
        axis = figures[4][1]
        lower, upper = axis.get_ylim()
        assert lower <= -7.0 and upper >= 0.0
        assert 0 in axis.get_yticks()
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [-2.0, -6.0])
        np.testing.assert_array_equal(axis.lines[2].get_ydata(), [-3.0, -7.0])
    finally:
        for figure, _ in figures:
            plt.close(figure)


def test_invalid_metric_scale_is_rejected_before_creating_plots():
    previous = plt.get_fignums()
    with pytest.raises(ValueError, match="metric_y_scale.*linear.*symlog"):
        runtime_plotting.plot_model_comparison(
            {"SMC": _table("bayesian"), "IMM": _table("imm")}, metric_y_scale="log"
        )
    assert plt.get_fignums() == previous


def test_invalid_plot_language_is_rejected_before_creating_plots():
    previous = plt.get_fignums()
    with pytest.raises(ValueError, match="plot_language.*de.*en"):
        runtime_plotting.plot_model_comparison(
            {"SMC": _table("bayesian"), "IMM": _table("imm")}, plot_language="fr"
        )
    assert plt.get_fignums() == previous


def test_comparison_aligns_by_origin_and_horizon_not_window_id_or_row_order():
    bayesian = _table("bayesian").iloc[[3, 0, 2, 1]]
    imm = _table("imm").iloc[[2, 1, 3, 0]]
    original_bayesian, original_imm = bayesian.copy(deep=True), imm.copy(deep=True)

    left, right = comparison.prepare_comparison(bayesian, imm)

    assert left["window_index"].tolist() == [0, 0, 1, 1]
    assert right["window_index"].tolist() == [10, 10, 20, 20]
    assert (
        left["horizon_step"].tolist() == right["horizon_step"].tolist() == [1, 2, 1, 2]
    )
    pd.testing.assert_frame_equal(bayesian, original_bayesian)
    pd.testing.assert_frame_equal(imm, original_imm)


@pytest.mark.parametrize("legacy_model", ["bayesian", "imm", None])
def test_comparison_normalizes_old_and_new_density_columns_exactly_once(legacy_model):
    tables = [_table("bayesian"), _table("imm")]
    for table in tables:
        table.loc[0, "log_predictive_density"] = 1.5
    expected = [-table["log_predictive_density"].copy() for table in tables]
    for model, table, values in zip(("bayesian", "imm"), tables, expected, strict=True):
        if model != legacy_model:
            table["gaussian_negative_log_predictive_density"] = values
            table.rename(
                columns={"energy_score_m": "gaussian_energy_score_m"}, inplace=True
            )
            table.drop(columns="log_predictive_density", inplace=True)
    originals = [table.copy(deep=True) for table in tables]

    for table, values in zip(
        comparison.prepare_comparison(*tables), expected, strict=True
    ):
        np.testing.assert_allclose(table["negative_log_predictive_density"], values)
        assert "log_predictive_density" not in table
        assert "energy_score_m" in table
    for table, original in zip(tables, originals, strict=True):
        pd.testing.assert_frame_equal(table, original)


@pytest.mark.parametrize("consistent", [True, False])
def test_comparison_checks_duplicated_density_conventions(consistent):
    table = _table("bayesian")
    table["negative_log_predictive_density"] = -table["log_predictive_density"]
    if consistent:
        left, _ = comparison.prepare_comparison(table, _table("imm"))
        np.testing.assert_allclose(
            left["negative_log_predictive_density"], [1, 3, 5, 7]
        )
    else:
        table.loc[0, "negative_log_predictive_density"] = 100.0
        with pytest.raises(ValueError, match="Conflicting"):
            comparison.prepare_comparison(table, _table("imm"))


def test_comparison_rejects_conflicting_gaussian_and_unprefixed_scores():
    table = _table("bayesian")
    table["gaussian_energy_score_m"] = table["energy_score_m"] + 1.0

    with pytest.raises(ValueError, match="Conflicting energy_score_m"):
        comparison.prepare_comparison(table, _table("imm"))


def test_comparison_accepts_untagged_and_compatible_legacy_csvs():
    bayesian, imm = _table("bayesian"), _table("imm")
    bayesian["nlpd_definition"] = "gaussian_latent_2d_v1"
    bayesian["evaluation_definition"] = "gaussian_latent_2d_gl64_runtime_v2"

    compared = comparison.prepare_comparison(bayesian, imm)

    for table in compared:
        assert "nlpd_definition" not in table
        assert "evaluation_definition" not in table


@pytest.mark.parametrize("problem", ["different", "within_csv"])
def test_comparison_rejects_incompatible_legacy_nlpd_definitions(problem):
    bayesian, imm = _table("bayesian"), _table("imm")
    bayesian["nlpd_definition"] = "gaussian_latent_2d_v1"
    imm["nlpd_definition"] = "gaussian_latent_2d_v1"
    if problem == "different":
        imm["nlpd_definition"] = "observation_predictive"
    else:
        bayesian.loc[0, "nlpd_definition"] = "observation_predictive"
    with pytest.raises(ValueError, match="NLPD|nlpd"):
        comparison.prepare_comparison(bayesian, imm)


@pytest.mark.parametrize("problem", ["different", "mixed", "old_runtime"])
def test_comparison_rejects_incompatible_legacy_evaluation_definitions(problem):
    bayesian, imm = _table("bayesian"), _table("imm")
    imm["evaluation_definition"] = "gaussian_latent_2d_gl64_runtime_v2"
    if problem == "different":
        imm["evaluation_definition"] = "empirical_regions"
    elif problem == "old_runtime":
        imm["evaluation_definition"] = "gaussian_latent_2d_gl64_runtime_v1"
    else:
        imm.loc[0, "evaluation_definition"] = "empirical_regions"
    with pytest.raises(ValueError, match="evaluation_definition"):
        comparison.prepare_comparison(bayesian, imm)


def test_comparison_uses_only_complete_common_forecast_origins():
    imm = _table("imm").iloc[2:]
    with pytest.warns(UserWarning, match="omitted|unmatched"):
        bayesian, matched_imm = comparison.prepare_comparison(_table("bayesian"), imm)
    assert bayesian["forecast_origin_seconds"].tolist() == [120, 120]
    assert matched_imm["forecast_origin_seconds"].tolist() == [120, 120]


@pytest.mark.parametrize("legacy_model", [None, "bayesian", "imm", "both"])
def test_comparison_preserves_runtimes_with_or_without_legacy_time(legacy_model):
    bayesian = _table("bayesian")
    imm = _table("imm")
    for name, table in (("bayesian", bayesian), ("imm", imm)):
        if legacy_model in {name, "both"}:
            table["time"] = pd.to_datetime(
                table["forecast_origin_seconds"] + table["horizon_seconds"],
                unit="s",
                utc=True,
            )
    left, right = comparison.prepare_comparison(bayesian, imm)
    np.testing.assert_array_equal(left["fit_runtime_seconds"], [0.01, 0.01, 0.02, 0.02])
    np.testing.assert_array_equal(
        right["fit_runtime_seconds"], [0.002, 0.002, 0.004, 0.004]
    )
    np.testing.assert_array_equal(
        left["forecast_origin_seconds"] + left["horizon_seconds"],
        right["forecast_origin_seconds"] + right["horizon_seconds"],
    )


def test_comparison_does_not_truncate_different_complete_forecast_horizons():
    imm = _table("imm").iloc[[0, 2]].copy()
    imm["prediction_count"] = 1
    with pytest.raises(ValueError, match="identical complete horizons"):
        comparison.prepare_comparison(_table("bayesian"), imm)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("empty", "empty"),
        ("missing", "Missing"),
        ("nonfinite", "finite"),
        ("negative", "non-negative"),
        ("mixed_method", "inference_method"),
        ("nonstring_method", "inference_method"),
        ("wrong_method", "inference_method"),
        ("unsupported_method", "inference_method"),
        ("duplicate", "Duplicate|duplicate"),
        ("incomplete", "horizon|prediction_count"),
        ("inconsistent_runtime", "runtime"),
        ("incorrect_error", "median|position_error"),
        ("inconsistent_origin", "window|origin"),
        ("fractional_step", "integer|horizon"),
        ("nonpositive_horizon", "positive"),
        ("unordered_horizons", "increasing"),
    ],
)
def test_comparison_rejects_invalid_tables_before_plotting(problem, message):
    table = _table("bayesian")
    if problem == "empty":
        table = table.iloc[:0]
    elif problem == "missing":
        table = table.drop(columns="energy_score_m")
    elif problem == "nonfinite":
        table.loc[0, "position_error_m"] = np.inf
    elif problem == "negative":
        table.loc[0, "position_error_m"] = -1
    elif problem == "mixed_method":
        table.loc[0, "inference_method"] = "mcmc"
    elif problem == "nonstring_method":
        table["inference_method"] = 5
    elif problem == "wrong_method":
        table["inference_method"] = "imm"
    elif problem == "unsupported_method":
        table["inference_method"] = "unsupported"
    elif problem == "duplicate":
        table = pd.concat([table, table.iloc[:1]], ignore_index=True)
    elif problem == "incomplete":
        table = table.drop(index=1)
    elif problem == "inconsistent_runtime":
        table.loc[0, "fit_runtime_seconds"] = 99
    elif problem == "incorrect_error":
        table.loc[0, "position_error_m"] = 99
    elif problem == "inconsistent_origin":
        table.loc[0, "forecast_origin_seconds"] = 99
    elif problem == "fractional_step":
        table["horizon_step"] = table["horizon_step"].astype(float)
        table.loc[0, "horizon_step"] = 1.5
    elif problem == "nonpositive_horizon":
        table.loc[0, "horizon_seconds"] = 0.0
    elif problem == "unordered_horizons":
        table.loc[0, "horizon_seconds"] = 6.0
    existing_figures = plt.get_fignums()
    with pytest.raises(ValueError, match=message):
        comparison.prepare_comparison(table, _table("imm"))
    assert plt.get_fignums() == existing_figures


@pytest.mark.parametrize(
    "problem", [None, "wrong_error", "missing_mean", "nonfinite", "mixed_estimate"]
)
def test_comparison_checks_mean_forecasts_independently_of_medians(problem):
    table = _table("imm")
    table["point_estimate"] = "mean"
    table["x_mean"] = table["x_actual"] + 2
    table["y_mean"] = table["y_actual"]
    table["position_error_m"] = 2.0
    if problem == "wrong_error":
        table["position_error_m"] = 3.0
    elif problem == "missing_mean":
        table = table.drop(columns="x_mean")
    elif problem == "nonfinite":
        table.loc[0, "x_mean"] = np.nan
    elif problem == "mixed_estimate":
        table.loc[0, "point_estimate"] = "median"
    if problem is None:
        _, aligned = comparison.prepare_comparison(_table("bayesian"), table)
        np.testing.assert_array_equal(aligned["position_error_m"], 2.0)
    else:
        with pytest.raises(ValueError, match="mean|finite|point_estimate"):
            comparison.prepare_comparison(_table("bayesian"), table)


@pytest.mark.parametrize("problem", ["reference", "horizons", "no_common"])
def test_comparison_rejects_incompatible_forecasts(problem):
    imm = _table("imm")
    if problem == "reference":
        imm["x_actual"] += 100
        imm["x_median"] += 100
    elif problem == "horizons":
        imm["horizon_seconds"] += 0.5
    else:
        imm["forecast_origin_seconds"] += 100
    with pytest.raises(ValueError, match="reference|horizon|common"):
        comparison.prepare_comparison(_table("bayesian"), imm)


def test_comparison_plots_eight_paired_metrics_and_correct_window_means(monkeypatch):
    left, right = comparison.prepare_comparison(_table("bayesian"), _table("imm"))
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    summary, figures = runtime_plotting.plot_bayesian_imm_comparison(left, right)
    try:
        assert len(figures) == len(shown) == 8
        indexed = summary.set_index("metric")
        assert indexed.loc["ade_m", "bayesian_ctrv"] == 6.0
        assert indexed.loc["ade_m", "imm"] == 9.25
        assert indexed.loc["fde_m", "bayesian_ctrv"] == 8.0
        assert (
            indexed.loc["mean_negative_log_predictive_density", "bayesian_ctrv"] == 4.0
        )
        assert (
            indexed.drop(index=["joint_coverage_50", "joint_coverage_90"])["preferred"]
            == "lower"
        ).all()
        assert indexed.loc["joint_coverage_50", "preferred"] == "near 50%"
        assert indexed.loc["joint_coverage_90", "preferred"] == "near 90%"
        assert indexed.loc["joint_coverage_50", "bayesian_ctrv"] == 0.5
        assert indexed.loc["joint_coverage_50", "imm"] == 0.25
        assert indexed.loc["joint_coverage_90", "bayesian_ctrv"] == 0.75
        assert indexed.loc["joint_coverage_90", "imm"] == 0.75
        assert figures[4][1].get_ylabel() == "NLPD"
        assert indexed.loc["fit_runtime_seconds", "bayesian_ctrv"] == 0.015
        expected = (
            ([3.5, 8.5], [7, 11.5]),
            ([4, 12], [8, 15]),
            ([np.sqrt(12.5), np.sqrt(84.5)], [np.sqrt(50), np.sqrt(144.5)]),
            ([3, 8], [4, 9]),
            ([2, 6], [3, 7]),
            ([0.01, 0.02], [0.002, 0.004]),
        )
        for (figure, axis), (bayesian_values, imm_values) in zip(
            [figures[index] for index in CURVE_PLOT_INDICES], expected, strict=True
        ):
            assert figure._suptitle.get_text() == "Bayesian CTRV vs. IMM"
            assert figure._suptitle.get_fontweight() == "bold"
            assert figure._suptitle.get_fontsize() == 13
            assert axis.get_xlabel() == "Time [s]"
            assert len(axis.lines) == 4
            np.testing.assert_allclose(axis.lines[0].get_xdata(), [0, 20])
            np.testing.assert_allclose(axis.lines[0].get_ydata(), bayesian_values)
            np.testing.assert_allclose(axis.lines[2].get_ydata(), imm_values)
            assert axis.lines[0].get_color() != axis.lines[2].get_color()
            assert (
                axis.lines[1].get_linestyle() == axis.lines[3].get_linestyle() == "--"
            )
            np.testing.assert_allclose(
                axis.lines[1].get_ydata(), np.mean(bayesian_values)
            )
            np.testing.assert_allclose(axis.lines[3].get_ydata(), np.mean(imm_values))
        for (_, axis), nominal, values in zip(
            figures[5:7], (50, 90), ([50, 25], [75, 75]), strict=True
        ):
            assert axis.get_xlabel() == ""
            assert axis.get_ylabel() == "Coverage [%]"
            lower, upper = axis.get_ylim()
            assert lower == 0.0 and upper > 100.0
            np.testing.assert_array_equal(axis.get_yticks(), [0, 20, 40, 60, 80, 100])
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                "Bayesian CTRV (SMC)",
                "IMM",
            ]
            np.testing.assert_allclose(
                [bar.get_height() for bar in axis.patches], values
            )
            assert [text.get_text() for text in axis.texts] == [
                f"{value:.1f}%" for value in values
            ]
            assert len(axis.lines) == 1
            np.testing.assert_allclose(axis.lines[0].get_ydata(), nominal)
            assert axis.lines[0].get_linestyle() == ":"
            assert axis.lines[0].get_label() == f"Nominal {nominal}%"
    finally:
        for figure, _ in figures:
            plt.close(figure)


@pytest.mark.parametrize(
    "problem", ["missing", "nonboolean", "missing_value", "nonnested"]
)
def test_comparison_rejects_invalid_coverage_flags_before_plotting(problem):
    table = _table("bayesian")
    if problem == "missing":
        table = table.drop(columns="joint_covered_50")
    elif problem == "nonnested":
        table.loc[0, "joint_covered_90"] = False
    else:
        table["joint_covered_50"] = table["joint_covered_50"].astype(object)
        table.loc[0, "joint_covered_50"] = (
            "False" if problem == "nonboolean" else np.nan
        )
    previous_figures = plt.get_fignums()
    with pytest.raises(ValueError, match="joint_covered|coverage"):
        comparison.prepare_comparison(table, _table("imm"))
    assert plt.get_fignums() == previous_figures


def test_final_coverage_counts_all_matched_predictions_with_different_horizon_lengths():
    tables = [_table(model).drop(index=3) for model in ("bayesian", "imm")]
    for table in tables:
        table["prediction_count"] = table.groupby("window_index")[
            "horizon_step"
        ].transform("size")
    left, right = comparison.prepare_comparison(*tables)
    summary, figures = runtime_plotting.plot_bayesian_imm_comparison(
        left, right, show=False
    )
    try:
        row = summary.set_index("metric").loc["joint_coverage_50"]
        assert row["bayesian_ctrv"] == pytest.approx(1 / 3)
        assert row["imm"] == pytest.approx(1 / 3)
        np.testing.assert_allclose(
            [bar.get_height() for bar in figures[5][1].patches], [100 / 3] * 2
        )
        assert [text.get_text() for text in figures[5][1].texts] == ["33.3%", "33.3%"]
    finally:
        for figure, _ in figures:
            plt.close(figure)


def test_comparison_script_reads_csv_without_running_models_or_saving_plots(
    tmp_path, monkeypatch, capsys
):
    module = runpy.run_path(SCRIPT)
    namespace = module["main"].__globals__
    monkeypatch.setattr("sys.argv", [str(SCRIPT)])
    from imm_predictor import player

    from bayestraj.validation import bayesian_ctrv_workflow

    def forbidden(*args, **kwargs):
        pytest.fail("CSV comparison must not run models")

    monkeypatch.setattr(
        bayesian_ctrv_workflow, "run_bayesian_ctrv_evaluation", forbidden
    )
    monkeypatch.setattr(player, "_load_optional_imm_tracker", forbidden)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    bayesian_csv, imm_csv = tmp_path / "bayesian.csv", tmp_path / "imm.csv"
    _smc_table().to_csv(bayesian_csv, index=False)
    _table("imm").to_csv(imm_csv, index=False)
    originals = [path.read_bytes() for path in (bayesian_csv, imm_csv)]
    _configure_pair(monkeypatch, namespace, bayesian_csv, imm_csv)
    previous_figures = set(plt.get_fignums())
    try:
        summary = module["main"]()

        assert len(summary) == 9
        assert len(shown) == 10
        assert set(tmp_path.iterdir()) == {bayesian_csv, imm_csv}
        assert [path.read_bytes() for path in (bayesian_csv, imm_csv)] == originals
        assert len(set(plt.get_fignums()) - previous_figures) == 10
        report = capsys.readouterr().out
        assert "Matched forecast origins: 2" in report
        assert "Gaussian" in report and "near 50%" in report and "near 90%" in report
        assert "50.0%" in report and "25.0%" in report
        assert "mean_negative_log_predictive_density" in report
        assert "mean_student_t_negative_log_predictive_density" in report
        assert "Student-t" in report
    finally:
        for figure_number in set(plt.get_fignums()) - previous_figures:
            plt.close(figure_number)


@pytest.mark.parametrize("show", [False, True])
def test_shared_comparison_reads_csvs_and_preserves_reports_and_figure_lifetime(
    tmp_path, monkeypatch, capsys, show
):
    bayesian_csv, imm_csv = tmp_path / "bayesian.csv", tmp_path / "imm.csv"
    _table("bayesian").iloc[::-1].to_csv(bayesian_csv, index=False)
    _table("imm").iloc[::-1].to_csv(imm_csv, index=False)
    original_csvs = [path.read_bytes() for path in (bayesian_csv, imm_csv)]
    previous_figures = set(plt.get_fignums())
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))

    try:
        bayesian, imm = comparison.read_comparison_csvs(str(bayesian_csv), imm_csv)
        summary = comparison.run_comparison(bayesian, imm, show=show)

        assert bayesian["forecast_origin_seconds"].tolist() == [100, 100, 120, 120]
        assert imm["window_index"].tolist() == [10, 10, 20, 20]
        assert len(summary) == 8
        indexed = summary.set_index("metric")
        assert indexed.loc["ade_m", "bayesian_ctrv"] == 6.0
        assert indexed.loc["ade_m", "imm"] == 9.25
        assert indexed.loc["fde_m", "bayesian_ctrv"] == 8.0
        assert indexed.loc["fde_m", "imm"] == 11.5
        assert indexed.loc["fit_runtime_seconds", "bayesian_ctrv"] == 0.015
        assert indexed.loc["fit_runtime_seconds", "imm"] == 0.003
        assert len(shown) == (8 if show else 0)
        assert len(set(plt.get_fignums()) - previous_figures) == (8 if show else 0)
        assert [path.read_bytes() for path in (bayesian_csv, imm_csv)] == original_csvs
        assert set(tmp_path.iterdir()) == {bayesian_csv, imm_csv}
        report = capsys.readouterr().out
        assert "Matched forecast origins: 2" in report
        assert "Matched forecast positions: 4" in report
        assert "Metrics for matched forecasts" in report
        assert "same latent Gaussian moment approximation" in report
    finally:
        for figure_number in set(plt.get_fignums()) - previous_figures:
            plt.close(figure_number)


@pytest.mark.parametrize("show_summary_table", [False, True])
@pytest.mark.parametrize("method", ["smc", "vi", "mcmc"])
def test_comparison_script_shows_plots_using_configured_csvs(
    tmp_path, monkeypatch, capsys, show_summary_table, method
):
    module = runpy.run_path(SCRIPT)
    namespace = module["main"].__globals__
    assert namespace["SHOW_SUMMARY_TABLE"] is True
    monkeypatch.setitem(namespace, "SHOW_SUMMARY_TABLE", show_summary_table)
    monkeypatch.setattr("sys.argv", [str(SCRIPT)])
    bayesian_csv, imm_csv = (
        tmp_path / "configured_bayesian.csv",
        tmp_path / "configured_imm.csv",
    )
    table = _table("bayesian").assign(inference_method=method)
    if method in {"vi", "mcmc"}:
        table["configured_observation_count"] = 5 if method == "vi" else 3
    table.to_csv(bayesian_csv, index=False)
    _table("imm").to_csv(imm_csv, index=False)
    _configure_pair(monkeypatch, namespace, bayesian_csv, imm_csv)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    previous_figures = set(plt.get_fignums())

    try:
        summary = module["main"]()

        indexed = summary.set_index("metric")
        batch_suffix = f", T={5 if method == 'vi' else 3}" if method != "smc" else ""
        assert (
            indexed.loc["ade_m", f"Bayesian CTRV ({method.upper()}{batch_suffix})"]
            == 6.0
        )
        assert indexed.loc["ade_m", "IMM"] == 9.25
        assert len(shown) == (10 if show_summary_table else 9)
        if method != "smc":
            count = 5 if method == "vi" else 3
            assert shown[0].axes[0].lines[1].get_label() == (
                f"Bayessches CTRV ({method.upper()}, T={count})"
            )
        assert "Matched forecast positions: 4" in capsys.readouterr().out
        assert set(tmp_path.iterdir()) == {bayesian_csv, imm_csv}
    finally:
        for figure_number in set(plt.get_fignums()) - previous_figures:
            plt.close(figure_number)


def test_comparison_reports_missing_directory_without_creating_outputs(
    tmp_path, monkeypatch
):
    module = runpy.run_path(SCRIPT)
    missing_directory = tmp_path / "absent"
    monkeypatch.setattr("sys.argv", [str(SCRIPT)])
    monkeypatch.setitem(module["main"].__globals__, "INPUT_DIR", missing_directory)
    with pytest.raises(SystemExit) as result:
        module["main"]()
    assert "Evaluation CSV directory not found" in str(result.value.code)
    assert str(missing_directory) in str(result.value.code)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("show_diagnostics", [False, True])
def test_bayesian_evaluator_exports_predictions_before_diagnostic_plots(
    tmp_path, monkeypatch, show_diagnostics
):
    module = runpy.run_path(ROOT / "scripts/model_evaluation/bayesian_ctrv.py")
    settings = module["main"].__globals__
    monkeypatch.setitem(
        settings, "EXPERIMENT", replace(settings["EXPERIMENT"], inference_method="smc")
    )
    predictions = _table("bayesian").rename(
        columns={"log_predictive_density": "negative_log_predictive_density"}
    )
    predictions["negative_log_predictive_density"] *= -1
    original = predictions.copy(deep=True)
    summary = object()
    output = tmp_path / "results/bayesian_ctrv_smc_evaluation.csv"
    monkeypatch.setattr(evaluation, "EVALUATION_OUTPUT_CSV", output)
    monkeypatch.setitem(settings, "OUTPUT_DIR", output.parent)
    monkeypatch.setitem(settings, "SHOW_ROLLING_DIAGNOSTICS_PLOT", show_diagnostics)
    monkeypatch.setattr(
        evaluation.workflow,
        "run_bayesian_ctrv_evaluation",
        lambda **kwargs: (predictions, summary),
    )
    plotted = []

    def plot(table, *, inference_selection):
        assert output.is_file()
        np.testing.assert_array_equal(
            pd.read_csv(output)["position_error_m"], [3, 4, 5, 12]
        )
        plotted.append(inference_selection)

    monkeypatch.setattr(
        evaluation.runtime_plotting, "plot_bayesian_ctrv_rolling_diagnostics", plot
    )
    returned, returned_summary = module["main"]([])
    assert returned is predictions and returned_summary is summary
    assert plotted == (["smc"] if show_diagnostics else [])
    assert output.is_file()
    exported = pd.read_csv(output)
    assert "time" not in exported
    pd.testing.assert_frame_equal(
        exported,
        original.rename(
            columns={
                "negative_log_predictive_density": "gaussian_negative_log_predictive_density",
                "energy_score_m": "gaussian_energy_score_m",
            }
        ).reindex(columns=evaluation.PREDICTION_CSV_COLUMNS),
    )
    pd.testing.assert_frame_equal(predictions, original)
