"""Scientific-coordinate and export checks for growth-analysis figures."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from bayestraj.validation.growth_plotting import plot_growth_analysis


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _inputs():
    times = np.array([2.0, 5.0, 9.0, 14.0])
    curves = []
    fits = []
    for model, method, scale in (
        ("IMM", "imm", 1.0),
        ("Bayesian CTRV (VI, T=7)", "vi", 2.0),
    ):
        for step, time in enumerate(times, start=1):
            value = 3.0 + scale * time**1.5
            curves.append(
                {
                    "model": model,
                    "inference_method": method,
                    "horizon_steps": step,
                    "horizon_seconds": time,
                    "ADE": value,
                    "RMSE": value,
                    "POSITION_RMSE": value + 1.0,
                    "SIGMA_POS": value * 0.8,
                    "joint_coverage_50": 0.45,
                    "joint_coverage_90": 0.87,
                }
            )
        for range_index, (start, end, label) in enumerate(
            [(2.0, 14.0, "Full horizon"), (2.0, 9.0, "0–9 s")]
        ):
            for function, exponent in [
                ("reference_power", 0.5),
                ("reference_power", 1.0),
                ("reference_power", 1.5),
                ("reference_power", 2.0),
                ("reference_power", 2.5),
                ("free_power", 1.5),
            ]:
                fits.append(
                    {
                        "model": model,
                        "metric": "ADE",
                        "fit_function": function,
                        "offset_c": 3.0,
                        "scaling_a": scale,
                        "exponent_b": exponent,
                        "horizon_min_seconds": start,
                        "horizon_max_seconds": end,
                        "range_index": range_index,
                        "range_label": label,
                        "fit_status": "ok",
                        "r_squared": 0.987654,
                        "fit_rmse": 0.456789,
                        "is_best_reference": function == "reference_power"
                        and exponent == 1.5,
                    }
                )
    return pd.DataFrame(curves), pd.DataFrame(fits)


def _axis(figures, kind, *, range_index=None, model=None):
    matches = [
        axis
        for figure, axis in figures
        if figure.get_label().startswith(f"{kind}_")
        and (range_index is None or f"range_{range_index}_" in figure.get_label())
        and (model is None or model in figure.get_label())
    ]
    assert len(matches) == 1
    return matches[0]


def test_empirical_curves_use_seconds_and_existing_method_colors():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves, fits, metrics=["ADE"], show=False, plot_types=("empirical",)
    )
    axis = _axis(figures, "empirical")

    np.testing.assert_array_equal(axis.lines[0].get_xdata(), [2, 5, 9, 14])
    np.testing.assert_allclose(
        axis.lines[0].get_ydata(), 3 + np.array([2, 5, 9, 14]) ** 1.5
    )
    assert [to_hex(line.get_color()) for line in axis.lines] == ["#e69f00", "#009e73"]
    assert "Bayessches CTRV (VI, T=7)" in axis.get_legend_handles_labels()[1]
    assert axis.get_xlabel() == "Vorhersagehorizont [s]"
    assert all(line.get_marker() in ("None", "", None) for line in axis.lines)


def test_default_error_view_focuses_on_six_growth_fit_plots():
    curves, fits = _inputs()
    curves["FDE"] = curves.ADE
    metrics = ("ADE", "FDE", "RMSE")
    fits = pd.concat(
        [fits.assign(metric=metric) for metric in metrics], ignore_index=True
    )
    figures = plot_growth_analysis(curves, fits, metrics=metrics, show=False)
    assert len(figures) == 6
    for metric in metrics:
        names = [
            figure.get_label()
            for figure, _axis in figures
            if f"_{metric.lower()}" in figure.get_label()
        ]
        assert len(names) == 2
        assert {name.split(f"_{metric.lower()}")[0] for name in names} == {
            "power_fit",
            "exponents",
        }
        # The longest interval is index 0 in this deliberately unsorted fixture.
        assert any(
            name.startswith(f"power_fit_{metric.lower()}_range_0_") for name in names
        )


def test_interactive_plots_wait_for_each_window_and_close_it_before_the_next(
    monkeypatch,
):
    curves, fits = _inputs()
    shown = []

    def show(*, block=False):
        assert block is True
        windows = plt.get_fignums()
        assert len(windows) == 1
        figure = plt.figure(windows[0])
        assert figure._suptitle.get_text()
        assert figure.axes[0].get_legend() is not None
        shown.append(figure.get_label())

    monkeypatch.setattr(plt, "show", show)
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=("ADE",),
        show=True,
        plot_types=("power_fit", "exponents"),
    )
    assert shown == [figure.get_label() for figure, _axis in figures]
    assert len(shown) == 2
    assert not plt.get_fignums()


def test_even_explicit_diagnostics_never_open_more_than_ten_windows():
    curves, fits = _inputs()
    curves["FDE"] = curves.ADE
    metrics = ("ADE", "FDE", "RMSE")
    fits = pd.concat(
        [fits.assign(metric=metric) for metric in metrics], ignore_index=True
    )
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=metrics,
        show=False,
        max_plots=10,
        plot_types=(
            "empirical",
            "power_fit",
            "exponents",
            "reference",
            "residuals",
            "log_log",
        ),
    )
    assert len(figures) == 10
    assert not plt.get_fignums()


def test_reference_and_free_curves_use_fitted_parameters_and_actual_ranges():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=["ADE"],
        show=False,
        plot_types=("reference", "power_fit"),
        plot_range_index=1,
    )
    axis = _axis(figures, "reference", range_index=1, model="model_0_")

    assert len(axis.lines) == 6
    assert len({str(line.get_linestyle()) for line in axis.lines[1:]}) >= 3
    for line, exponent in zip(axis.lines[1:], [0.5, 1, 1.5, 2, 2.5], strict=True):
        x = line.get_xdata()
        assert x.min() == pytest.approx(2)
        assert x.max() == pytest.approx(9)
        np.testing.assert_allclose(line.get_ydata(), 3 + x**exponent)

    axis = _axis(figures, "power_fit", range_index=1)
    fitted = [line for line in axis.lines if line.get_linestyle() == "--"]
    assert len(fitted) == 2
    for line, scale in zip(fitted, [1.0, 2.0], strict=True):
        np.testing.assert_allclose(
            line.get_ydata(), 3 + scale * line.get_xdata() ** 1.5
        )
        assert r"$b = 1{,}5000$" in line.get_label()


@pytest.mark.parametrize("kind", ("power_fit", "log_log"))
@pytest.mark.parametrize("metric", ("ADE", "SIGMA_POS"))
@pytest.mark.parametrize("language", ("de", "en"))
def test_free_fit_is_black_and_shows_its_equation_below_the_axis(
    kind, metric, language
):
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"]
    fits = fits.loc[fits.model == "IMM"].assign(
        metric=metric, offset_c=3.25, scaling_a=0.125, exponent_b=1.625
    )
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=(metric,),
        show=False,
        plot_language=language,
        plot_types=(kind,),
    )
    axis = _axis(figures, kind)
    fitted = [line for line in axis.lines if line.get_linestyle() == "--"]
    assert len(fitted) == 1
    assert to_hex(fitted[0].get_color()) == "#000000"
    assert to_hex(axis.lines[0].get_color()) == "#e69f00"
    notes = "\n".join(text.get_text() for text in axis.figure.texts)
    assert "(t)" in notes and "$t$ in s" in notes
    assert r"\tau" not in notes
    numbers = (
        ("3{,}25", "0{,}125", "1{,}6250")
        if language == "de"
        else ("3.25", "0.125", "1.6250")
    )
    assert all(number in notes for number in numbers)
    assert (r"\sigma" if metric == "SIGMA_POS" else r"\mathrm{ADE}") in notes
    assert "in s" in notes and "in m" in notes
    axis.figure.canvas.draw()
    renderer = axis.figure.canvas.get_renderer()
    footer = [text for text in axis.figure.texts if "$t$ in s" in text.get_text()]
    assert len(footer) == 1
    assert (
        footer[0].get_window_extent(renderer).y1
        < axis.xaxis.label.get_window_extent(renderer).y0
    )


def test_fit_equations_identify_models_when_multiple_models_are_plotted():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves, fits, metrics=("ADE",), show=False, plot_types=("power_fit",)
    )
    axis = _axis(figures, "power_fit")
    notes = "\n".join(text.get_text() for text in axis.figure.texts)
    assert "IMM:" in notes
    assert "Bayessches CTRV (VI, T=7):" in notes
    assert notes.count("t^{1{,}5000}") == 2


def test_fit_equation_renders_small_coefficients_as_scientific_notation():
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"]
    fits = fits.loc[fits.model == "IMM"].assign(scaling_a=1.234e-6)
    figures = plot_growth_analysis(
        curves, fits, metrics=("ADE",), show=False, plot_types=("power_fit",)
    )
    axis = _axis(figures, "power_fit")
    notes = "\n".join(text.get_text() for text in axis.figure.texts)
    assert r"1{,}234\times 10^{-6}" in notes
    axis.figure.canvas.draw()


@pytest.mark.parametrize("language", ("de", "en"))
@pytest.mark.parametrize("method", ("imm", "smc", "vi", "mcmc"))
def test_power_fit_title_legend_and_quality_are_consistent_across_methods(
    language, method
):
    curves, fits = _inputs()
    model = "IMM" if method == "imm" else f"Bayesian CTRV ({method.upper()})"
    curves = curves.loc[curves.model == "IMM"].assign(
        model=model, inference_method=method
    )
    fits = fits.loc[fits.model == "IMM"].assign(
        model=model,
        exponent_b=0.991277,
        range_label="0\u2013\u221e s",
        range_lower_seconds=0.0,
        range_upper_seconds=np.nan,
    )
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=("ADE",),
        show=False,
        plot_language=language,
        plot_types=("power_fit",),
    )
    axis = _axis(figures, "power_fit")
    title = (
        "Analyse des Fehlerwachstums (ADE)"
        if language == "de"
        else "Error growth analysis (ADE)"
    )
    assert axis.figure._suptitle.get_text() == title
    fitted = [line for line in axis.lines if line.get_linestyle() == "--"][0]
    expected_label = (
        r"Potenzfunktion ($b = 0{,}9913$)"
        if language == "de"
        else "Power function ($b = 0.9913$)"
    )
    assert fitted.get_label() == expected_label
    assert model not in fitted.get_label()
    assert to_hex(fitted.get_color()) == "#000000"
    notes = "\n".join(text.get_text() for text in axis.figure.texts)
    assert "\u221e" not in notes
    assert "$R^2 = " in notes and "Fit-RMSE" in notes
    expected = ("0{,}9877", "0{,}4568") if language == "de" else ("0.9877", "0.4568")
    assert all(number in notes for number in expected)
    equation_line = next(
        index for index, line in enumerate(notes.splitlines()) if r"\widehat" in line
    )
    quality_line = next(
        index for index, line in enumerate(notes.splitlines()) if "$R^2" in line
    )
    assert quality_line == equation_line + 1


@pytest.mark.parametrize("kind", ("power_fit", "log_log"))
@pytest.mark.parametrize("metric", ("ADE", "FDE", "RMSE", "POSITION_RMSE", "SIGMA_POS"))
def test_fit_analysis_title_follows_metric_in_linear_and_log_plots(kind, metric):
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"].copy()
    curves[metric] = curves.ADE
    fits = fits.loc[fits.model == "IMM"].assign(metric=metric)
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=(metric,),
        show=False,
        plot_types=(kind,),
    )
    axis = _axis(figures, kind)
    title = axis.figure._suptitle.get_text()
    assert title.startswith(
        "Analyse des Unsicherheitswachstums"
        if metric == "SIGMA_POS"
        else "Analyse des Fehlerwachstums"
    )
    assert (
        r"\sigma"
        if metric == "SIGMA_POS"
        else "RMSE"
        if metric == "POSITION_RMSE"
        else metric
    ) in title


@pytest.mark.parametrize(
    "configured_label", ("0\u201310 s", "Full horizon", "0\u2013\u221e s")
)
def test_partial_fit_title_uses_actual_evaluated_times(configured_label):
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"]
    fits = fits.loc[fits.model == "IMM"].assign(range_label=configured_label)
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=("ADE",),
        show=False,
        plot_types=("power_fit",),
        plot_range_index=1,
    )
    axis = _axis(figures, "power_fit")
    assert (
        axis.figure._suptitle.get_text()
        == "Analyse des Fehlerwachstums (ADE) \u00b7 2\u20139 s"
    )
    assert "\u221e" not in "\n".join(text.get_text() for text in axis.figure.texts)


@pytest.mark.parametrize(
    "offset, omitted",
    [(0.0, True), (2.592e-23, True), (-2.592e-23, True), (1e-9, False), (3.25, False)],
)
def test_negligible_offset_is_only_hidden_in_the_equation(offset, omitted):
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"]
    fits = fits.loc[fits.model == "IMM"].assign(offset_c=offset)
    original_fits = fits.copy(deep=True)
    original_curves = curves.copy(deep=True)
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=("ADE",),
        show=False,
        plot_types=("power_fit",),
    )
    axis = _axis(figures, "power_fit")
    footer = next(
        text.get_text() for text in axis.figure.texts if "$t$ in s" in text.get_text()
    )
    equation = footer.splitlines()[0]
    assert (" + " not in equation) is omitted
    if omitted and offset != 0:
        assert r"\approx" in equation
    fitted = [line for line in axis.lines if line.get_linestyle() == "--"][0]
    np.testing.assert_array_equal(
        fitted.get_ydata(), offset + fitted.get_xdata() ** 1.5
    )
    pd.testing.assert_frame_equal(fits, original_fits)
    pd.testing.assert_frame_equal(curves, original_curves)


def test_missing_fit_diagnostics_are_labeled_without_recomputing_scores():
    curves, fits = _inputs()
    fits = fits.drop(columns=["r_squared", "fit_rmse"])
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=("ADE",),
        show=False,
        plot_language="en",
        plot_types=("power_fit",),
    )
    notes = "\n".join(
        text.get_text() for text in _axis(figures, "power_fit").figure.texts
    )
    assert "$R^2$ = n/a" in notes
    assert "Fit-RMSE = n/a" in notes


def test_unused_model_fits_do_not_change_the_displayed_analysis():
    curves, fits = _inputs()
    curves = curves.loc[curves.model == "IMM"]
    figures = plot_growth_analysis(
        curves, fits, metrics=("ADE",), show=False, plot_types=("power_fit",)
    )
    axis = _axis(figures, "power_fit")
    assert axis.figure._suptitle.get_text() == "Analyse des Fehlerwachstums (ADE)"
    assert len(axis.lines) == 2


def test_exact_fit_residuals_and_grouped_exponents():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=["ADE"],
        show=False,
        plot_types=("residuals", "exponents"),
        plot_range_index=1,
    )
    residual_axis = _axis(figures, "residuals", range_index=1)
    residuals = [
        line for line in residual_axis.lines if not line.get_label().startswith("_")
    ]
    assert len(residuals) == 2
    for line in residuals:
        np.testing.assert_array_equal(line.get_xdata(), [2, 5, 9])
        np.testing.assert_allclose(line.get_ydata(), 0, atol=1e-12)
    exponent_axis = _axis(figures, "exponents")
    np.testing.assert_allclose(
        [patch.get_height() for patch in exponent_axis.patches], 1.5
    )
    assert len(exponent_axis.patches) == 4
    assert not exponent_axis.collections  # No invented confidence intervals.


def test_log_plot_excludes_invalid_values_and_explains_offset():
    curves, fits = _inputs()
    curves.loc[:2, "ADE"] = [0, -1, np.nan]
    curves.loc[0, "horizon_seconds"] = 0
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=["ADE"],
        show=False,
        plot_language="en",
        plot_types=("log_log",),
    )
    axis = _axis(figures, "log_log")

    assert axis.get_xscale() == axis.get_yscale() == "log"
    for line in axis.lines:
        assert (line.get_xdata() > 0).all()
        assert (line.get_ydata() > 0).all()
        assert np.isfinite(line.get_ydata()).all()
    notes = " ".join(text.get_text() for text in axis.figure.texts)
    assert "offset" in notes.lower()
    assert "slope" in notes.lower()
    assert "b" in notes


def test_failed_fits_are_skipped_and_no_empty_figures_are_created():
    curves, fits = _inputs()
    fits["fit_status"] = "failed"
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=["ADE"],
        show=False,
        plot_types=("empirical", "power_fit", "exponents"),
    )
    assert len(figures) == 1
    assert {figure.get_label().split("_ade")[0] for figure, _ in figures} == {
        "empirical",
    }
    assert (
        plot_growth_analysis(
            curves.assign(ADE=np.nan), fits, metrics=["ADE"], show=False
        )
        == ()
    )


def test_uncertainty_and_endpoint_rmse_share_meter_axis_and_coverage_is_prefix():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves,
        fits.iloc[:0],
        metrics=["SIGMA_POS"],
        uncertainty=True,
        show=False,
        plot_language="en",
    )
    axis = _axis(figures, "uncertainty", model="model_0_")
    assert axis.get_ylabel().endswith("[m]")
    np.testing.assert_allclose(
        axis.lines[0].get_ydata(), curves.loc[curves.model == "IMM", "SIGMA_POS"]
    )
    np.testing.assert_allclose(
        axis.lines[1].get_ydata(), curves.loc[curves.model == "IMM", "POSITION_RMSE"]
    )
    coverage = axis.figure.axes[1]
    assert "through H" in coverage.get_ylabel()
    np.testing.assert_allclose(coverage.lines[0].get_ydata(), 45)
    np.testing.assert_allclose(coverage.lines[1].get_ydata(), 87)
    assert {50, 90} <= {float(line.get_ydata()[0]) for line in coverage.lines[2:]}
    assert (
        "calibrat"
        not in " ".join(text.get_text() for text in axis.figure.texts).lower()
    )


def test_missing_uncertainty_is_not_substituted_from_error_metrics():
    curves, fits = _inputs()
    figures = plot_growth_analysis(
        curves.assign(SIGMA_POS=np.nan),
        fits.iloc[:0],
        metrics=["SIGMA_POS"],
        uncertainty=True,
        show=False,
    )
    assert figures == ()


def test_saved_figures_have_safe_distinct_names_and_leave_no_open_windows(tmp_path):
    curves, fits = _inputs()
    before = plt.get_fignums()
    figures = plot_growth_analysis(
        curves,
        fits,
        metrics=["ADE"],
        output_dir=tmp_path,
        show=False,
        plot_language="en",
        plot_types=(
            "empirical",
            "reference",
            "power_fit",
            "exponents",
            "residuals",
            "log_log",
        ),
    )
    outputs = list(tmp_path.glob("*.png"))
    assert len(outputs) == len(figures) == 7
    assert all(re.fullmatch(r"[a-z0-9_]+\.png", path.name) for path in outputs)
    assert any("bayesian_ctrv_vi_t_7" in path.name for path in outputs)
    assert all(path.stat().st_size > 1000 for path in outputs)
    assert plt.get_fignums() == before
    axis = _axis(figures, "empirical")
    assert "Bayesian CTRV (VI, T=7)" in axis.get_legend_handles_labels()[1]
    assert axis.get_xlabel() == "Prediction horizon [s]"


def test_invalid_language_is_reported_before_creating_figures():
    curves, fits = _inputs()
    with pytest.raises(ValueError, match="plot_language"):
        plot_growth_analysis(
            curves, fits, metrics=["ADE"], plot_language="fr", show=False
        )


def test_optional_exponent_intervals_are_drawn_only_when_finite_and_ordered():
    curves, fits = _inputs()
    fits["exponent_ci_lower"] = np.nan
    fits["exponent_ci_upper"] = np.nan
    free_indices = fits.index[fits.fit_function == "free_power"]
    fits.loc[free_indices[0], ["exponent_ci_lower", "exponent_ci_upper"]] = [1.2, 1.8]
    fits.loc[free_indices[1], ["exponent_ci_lower", "exponent_ci_upper"]] = [
        1.0,
        np.inf,
    ]
    fits.loc[free_indices[2], ["exponent_ci_lower", "exponent_ci_upper"]] = [1.8, 1.2]

    figures = plot_growth_analysis(curves, fits, metrics=["ADE"], show=False)
    axis = _axis(figures, "exponents")
    assert len(axis.collections) == 1
    segment = axis.collections[0].get_segments()[0]
    np.testing.assert_allclose(segment[:, 1], [1.2, 1.8])


def test_partial_interval_fit_is_not_presented_as_full_horizon_log_fit():
    curves, fits = _inputs()
    fits = fits.loc[fits.range_index == 1]
    figures = plot_growth_analysis(
        curves, fits, metrics=["ADE"], show=False, plot_types=("log_log",)
    )
    axis = _axis(figures, "log_log")
    assert len(axis.lines) == 2
    assert all(line.get_linestyle() == "-" for line in axis.lines)


def test_multiple_windows_of_same_method_keep_distinct_related_colors():
    curves, fits = _inputs()
    larger_window = curves.loc[curves.inference_method == "vi"].assign(
        model="Bayesian CTRV (VI, T=14)"
    )
    curves = pd.concat([curves, larger_window], ignore_index=True)
    figures = plot_growth_analysis(
        curves, fits.iloc[:0], metrics=["ADE"], show=False, plot_types=("empirical",)
    )
    colors = [to_hex(line.get_color()) for line in _axis(figures, "empirical").lines]
    assert colors[:2] == ["#e69f00", "#009e73"]
    assert len(set(colors)) == 3


def test_many_figures_close_during_batch_generation():
    curves, fits = _inputs()
    metrics = [f"METRIC_{index}" for index in range(9)]
    for metric in metrics:
        curves[metric] = curves.ADE
    fits = pd.concat(
        [fits.assign(metric=metric) for metric in metrics], ignore_index=True
    )
    before = plt.get_fignums()

    figures = plot_growth_analysis(curves, fits, metrics=metrics, show=False)

    assert len(figures) == 10
    assert plt.get_fignums() == before


def test_empirical_model_remains_visible_when_its_free_fit_fails():
    curves, fits = _inputs()
    failed = (fits.model != "IMM") & (fits.fit_function == "free_power")
    fits.loc[failed, "fit_status"] = "failed"

    figures = plot_growth_analysis(curves, fits, metrics=["ADE"], show=False)

    axis = _axis(figures, "power_fit", range_index=0)
    assert len(axis.lines) == 3
    assert "Bayessches CTRV (VI, T=7)" in axis.get_legend_handles_labels()[1]


def test_numerically_overflowing_fit_is_skipped_without_empty_residual_figures():
    curves, fits = _inputs()
    fits["offset_c"] = 1e308
    fits["scaling_a"] = 1e308

    figures = plot_growth_analysis(curves, fits, metrics=["ADE"], show=False)

    assert len(figures) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"max_plots": 0},
        {"max_plots": 11},
        {"plot_types": ("unknown",)},
        {"plot_range_index": -1},
    ],
)
def test_invalid_plot_selection_does_not_create_windows(options):
    curves, fits = _inputs()
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        plot_growth_analysis(curves, fits, metrics=("ADE",), show=False, **options)
    assert plt.get_fignums() == before


def test_uncertainty_panels_also_obey_the_window_limit():
    curves, fits = _inputs()
    third = curves.loc[curves.model == "IMM"].assign(model="Another IMM")
    curves = pd.concat([curves, third], ignore_index=True)
    figures = plot_growth_analysis(
        curves,
        fits.iloc[:0],
        metrics=("SIGMA_POS",),
        show=False,
        plot_types=("uncertainty",),
        max_plots=2,
    )
    assert len(figures) == 2
    assert all(len(figure.axes) == 2 for figure, _axis in figures)
    assert not plt.get_fignums()
