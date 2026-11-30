"""Growth analysis fits saved curves and bootstraps complete origin blocks."""

import dataclasses
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bayestraj.validation import growth_analysis, growth_data
from bayestraj.validation.growth_fitting import GrowthFitConfig


def known_data(*, exponent=1.5, origins=40, steps=20):
    records = []
    for origin in range(origins):
        for h in range(1, steps + 1):
            value = 2.0 + (0.2 + origin / 2000) * h**exponent
            records.append(
                dict(
                    model="IMM",
                    inference_method="imm",
                    configured_observation_count=np.nan,
                    forecast_origin_seconds=float(origin),
                    horizon_steps=h,
                    horizon_seconds=float(h),
                    ADE=value,
                    FDE=value,
                    RMSE=value,
                    POSITION_RMSE=value,
                    SIGMA_POS=value,
                    joint_coverage_50=0.5,
                    joint_coverage_90=0.9,
                )
            )
    raw = pd.DataFrame(records)
    audit = pd.DataFrame([dict(model="IMM", uncertainty_status="available")])
    return growth_data.GrowthDataset(
        growth_data.aggregate_origin_metrics(raw), raw, audit
    )


def test_known_power_is_recovered_and_reference_ranked_separately():
    fitted = growth_analysis.fit_growth_analysis(
        known_data(), metrics=("FDE",), horizon_ranges_seconds=((0, None),)
    )
    free = fitted.query("fit_function == 'free_power'").iloc[0]
    assert free.fit_status == "ok"
    assert free.exponent_b == pytest.approx(1.5, abs=1e-5)
    assert free.offset_c == pytest.approx(2.0, abs=1e-5)
    best = fitted.query("is_best_reference")
    assert len(best) == 1 and best.iloc[0].exponent_b == pytest.approx(1.5)
    assert not free.is_best_reference
    assert free.num_points == 20
    assert fitted.exponent_ci_lower.isna().all()


def test_adjacent_ranges_are_half_open_and_do_not_share_horizons():
    fitted = growth_analysis.fit_growth_analysis(
        known_data(),
        metrics=("FDE",),
        horizon_ranges_seconds=((0, 10), (10, None)),
    ).query("fit_function == 'free_power'")
    assert fitted.num_points.tolist() == [9, 11]
    assert fitted.horizon_max_seconds.iloc[0] == 9
    assert fitted.horizon_min_seconds.iloc[1] == 10


def test_moving_block_indices_preserve_consecutive_origins():
    positions = growth_analysis.moving_block_indices(50, 5, np.random.default_rng(42))
    assert len(positions) == 50
    assert np.all((positions >= 0) & (positions < 50))
    for block in positions.reshape(-1, 5):
        np.testing.assert_array_equal(np.diff(block), np.ones(4))


def test_bootstrap_refuses_blocks_shorter_than_forecast_overlap():
    with pytest.raises(ValueError, match="overlap|block"):
        growth_analysis.fit_growth_analysis(
            known_data(),
            metrics=("FDE",),
            horizon_ranges_seconds=((0, None),),
            bootstrap=growth_analysis.BootstrapConfig(
                replicates=10, block_length_origins=2
            ),
        )


def test_bootstrap_returns_deterministic_intervals_only_for_origin_data():
    data = known_data(origins=80, steps=10)
    options = dict(
        metrics=("FDE",),
        horizon_ranges_seconds=((0, None),),
        bootstrap=growth_analysis.BootstrapConfig(
            replicates=12, block_length_origins=10, seed=13
        ),
    )
    first = growth_analysis.fit_growth_analysis(data, **options)
    second = growth_analysis.fit_growth_analysis(data, **options)
    free = first.query("fit_function == 'free_power'").iloc[0]
    assert free.bootstrap_status == "ok"
    assert free.exponent_ci_lower <= 1.5 + 1e-6
    assert free.exponent_ci_upper >= 1.5 - 1e-6
    pd.testing.assert_frame_equal(first, second)
    aggregated = dataclasses.replace(data, origins=pd.DataFrame())
    result = growth_analysis.fit_growth_analysis(aggregated, **options)
    free = result.query("fit_function == 'free_power'").iloc[0]
    assert free.bootstrap_status == "unavailable_aggregated"
    assert np.isnan(free.exponent_ci_lower)


def test_missing_uncertainty_is_an_explicit_fit_status():
    data = known_data()
    curves = data.curves.assign(SIGMA_POS=np.nan)
    result = growth_analysis.fit_growth_analysis(
        dataclasses.replace(data, curves=curves),
        metrics=("SIGMA_POS",),
        horizon_ranges_seconds=((0, None),),
    )
    assert result.fit_status.eq("missing_uncertainty").all()
    assert result.scaling_a.isna().all()


def test_invalid_configuration_is_rejected_before_loading_missing_data(tmp_path):
    with pytest.raises(ValueError, match="metric|METRIC"):
        growth_analysis.run_growth_analysis(
            tmp_path / "absent",
            tmp_path / "out",
            tmp_path / "figures",
            metrics=("NLPD",),
            show_plots=False,
        )
    assert not (tmp_path / "out").exists()


def test_reference_rows_and_free_fit_coexist_without_extra_parameters_hiding():
    result = growth_analysis.fit_growth_analysis(
        known_data(),
        metrics=("FDE",),
        reference_exponents=(0.5, 1.5),
        fit_config=GrowthFitConfig(fit_offset=False),
        horizon_ranges_seconds=((0, None),),
    )
    assert len(result) == 3
    assert result.offset_c.eq(0).all()
    assert set(result.fit_function) == {"reference_power", "free_power"}


@pytest.mark.parametrize("method", ("imm", "smc", "vi", "mcmc"))
def test_method_entrypoints_analyze_saved_data_without_exporting(
    tmp_path, monkeypatch, method
):
    source = tmp_path / "saved"
    source.mkdir()
    labels = {
        "imm": "IMM",
        "smc": "Bayesian CTRV (SMC)",
        "vi": "Bayesian CTRV (VI, T=7)",
        "mcmc": "Bayesian CTRV (MCMC, T=7)",
    }
    summary = pd.concat(
        [
            known_data().curves.assign(model=label, inference_method=name)
            for name, label in labels.items()
        ],
        ignore_index=True,
    ).rename(
        columns={
            "horizon_steps": "prediction_count",
            "horizon_seconds": "mean_horizon_seconds",
            "ADE": "ade_m",
            "FDE": "fde_m",
            "RMSE": "rmse_m",
        }
    )
    summary.to_csv(source / "forecast_steps_summary.csv", index=False)
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / "analysis"
    figures = tmp_path / "figures"
    folder = "imm" if method == "imm" else f"ctrv_{method}"
    script = runpy.run_path(root / f"scripts/growth_evaluation/analyze_{folder}.py")
    settings = script["main"].__globals__
    assert script["ANALYZE_ERROR"] and script["ANALYZE_UNCERTAINTY"]
    assert not {
        "OUTPUT_DIR",
        "FIGURE_DIR",
        "FIT_CONFIG",
        "BOOTSTRAP",
        "INFERENCE_METHOD",
        "REFERENCE_EXPONENTS",
        "MAX_PLOTS",
        "PLOT_RANGE_INDEX",
        "PLOT_TYPES",
        "UNCERTAINTY_PLOT_TYPES",
        "SAVE_PLOTS",
        "SAVE_CSV",
    }.intersection(script)
    monkeypatch.setitem(settings, "INPUT_DIR", source)
    monkeypatch.setattr(
        growth_analysis,
        "_export_table",
        lambda *args: pytest.fail("Growth scripts must not export CSVs"),
    )
    with pytest.warns(UserWarning, match="aggregated"):
        results = script["main"](["--no-show"])
    assert set(results) == {"error", "uncertainty"}
    for result in results.values():
        assert not result.figures
        assert set(result.fits.model) == {labels[method]}
        assert result.data.curves.inference_method.eq(method).all()
    references = pd.concat([result.reference_comparison for result in results.values()])
    assert set(references.analysis) == {"error", "uncertainty"}
    assert references.fit_function.eq("reference_power").all()
    assert not output.exists()
    assert not figures.exists()
    assert not (source / "metadata.json").exists()


@pytest.mark.parametrize("method", ("imm", "smc", "vi", "mcmc"))
def test_growth_scripts_only_display_plots_by_default(tmp_path, monkeypatch, method):
    data = known_data()
    data = dataclasses.replace(
        data,
        curves=data.curves.assign(inference_method=method),
        origins=data.origins.assign(inference_method=method),
    )
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _: data)
    plots = []

    def plot(*args, **options):
        plots.append(options)
        return ()

    monkeypatch.setattr(growth_analysis.growth_plotting, "plot_growth_analysis", plot)
    root = Path(__file__).resolve().parents[3]
    folder = "imm" if method == "imm" else f"ctrv_{method}"
    script = runpy.run_path(root / f"scripts/growth_evaluation/analyze_{folder}.py")
    output, figures = tmp_path / "results", tmp_path / "figures"
    monkeypatch.setitem(script["main"].__globals__, "METRICS", ("FDE",))
    monkeypatch.setitem(
        script["main"].__globals__, "HORIZON_RANGES_SECONDS", ((0, None),)
    )
    results = script["main"]([])

    assert set(results) == {"error", "uncertainty"}
    assert len(plots) == 2
    assert all(options["show"] and options["output_dir"] is None for options in plots)
    assert not output.exists()
    assert not figures.exists()


def test_configured_method_uses_shared_defaults_without_header_output_paths(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _: known_data())
    results = growth_analysis.run_configured_analysis(
        argv=["--no-show"],
        input_dir=tmp_path / "input",
        inference_method="imm",
        metrics=("FDE",),
        horizon_ranges_seconds=((0, None),),
    )
    expected = growth_analysis.fit_growth_analysis(
        known_data(),
        metrics=("FDE",),
        horizon_ranges_seconds=((0, None),),
        fit_config=GrowthFitConfig(),
        bootstrap=growth_analysis.BootstrapConfig(),
    )
    pd.testing.assert_frame_equal(
        results["error"].fits.drop(columns="analysis"), expected
    )
    assert set(results) == {"error", "uncertainty"}
    assert not results["error"].figures and not results["uncertainty"].figures


def test_combined_method_analysis_reads_primary_data_once(tmp_path, monkeypatch):
    calls = []

    def read_saved(path):
        calls.append(path)
        return known_data()

    monkeypatch.setattr(growth_data, "read_growth_data", read_saved)
    results = growth_analysis.run_method_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        inference_method="imm",
        show_plots=False,
        save_csv=False,
    )
    assert len(calls) == 1
    assert set(results) == {"error", "uncertainty"}
    assert results["error"].data is results["uncertainty"].data or (
        results["error"].data.curves.equals(results["uncertainty"].data.curves)
    )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "flag, expected",
    [("--no-error", {"uncertainty"}), ("--no-uncertainty", {"error"})],
)
def test_method_entrypoint_cli_can_select_one_analysis(
    tmp_path, monkeypatch, flag, expected
):
    root = Path(__file__).resolve().parents[3]
    script = runpy.run_path(root / "scripts/growth_evaluation/analyze_imm.py")
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    results = script["main"](
        [
            flag,
            "--no-show",
            "--input-dir",
            str(tmp_path / "input"),
            "--metrics",
            "FDE",
        ]
    )
    assert set(results) == expected
    if "error" in results:
        assert results["error"].fits.metric.eq("FDE").all()
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "figures").exists()


def test_missing_uncertainty_keeps_error_exports_available(tmp_path, monkeypatch):
    data = known_data()
    data = dataclasses.replace(
        data,
        curves=data.curves.assign(SIGMA_POS=np.nan),
        origins=data.origins.assign(SIGMA_POS=np.nan),
        audit=data.audit.assign(uncertainty_status="missing_uncertainty"),
    )
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: data)
    results = growth_analysis.run_method_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        inference_method="imm",
        show_plots=False,
    )
    assert results["error"].fits.fit_status.eq("ok").all()
    assert results["uncertainty"].fits.fit_status.eq("missing_uncertainty").all()
    assert (tmp_path / "out/imm/error_growth_fit_summary.csv").is_file()
    assert (tmp_path / "out/imm/uncertainty_growth_input_audit.csv").is_file()
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("limit, expected", ((10, 4), (3, 3)))
def test_method_analysis_shares_one_plot_budget_and_displays_sequentially(
    tmp_path, monkeypatch, limit, expected
):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    windows = []

    def show(*, block):
        assert block is True
        assert len(plt.get_fignums()) == 1
        windows.append(plt.gcf())

    monkeypatch.setattr(plt, "show", show)
    results = growth_analysis.run_method_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        inference_method="imm",
        max_plots=limit,
        save_csv=False,
    )
    assert sum(len(result.figures) for result in results.values()) == expected
    assert len(windows) == expected
    assert not plt.get_fignums()
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"analyze_error": False}, {"uncertainty"}),
        ({"analyze_uncertainty": False}, {"error"}),
    ],
)
def test_combined_analysis_can_disable_either_part(
    tmp_path, monkeypatch, options, expected
):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    results = growth_analysis.run_method_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        inference_method="imm",
        show_plots=False,
        save_csv=False,
        **options,
    )
    assert set(results) == expected


@pytest.mark.parametrize(
    "options",
    [
        {"inference_method": "unknown"},
        {
            "inference_method": "imm",
            "analyze_error": False,
            "analyze_uncertainty": False,
        },
        {"inference_method": "imm", "max_plots": 11},
    ],
)
def test_invalid_method_analysis_options_fail_before_loading(
    tmp_path, monkeypatch, options
):
    monkeypatch.setattr(
        growth_data,
        "read_growth_data",
        lambda _path: pytest.fail("Invalid settings must fail before loading"),
    )
    with pytest.raises(ValueError):
        growth_analysis.run_method_growth_analysis(
            tmp_path / "input", tmp_path / "out", tmp_path / "figures", **options
        )


def test_absent_method_does_not_export_other_methods(tmp_path, monkeypatch):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    with pytest.raises(ValueError, match="smc"):
        growth_analysis.run_method_growth_analysis(
            tmp_path / "input",
            tmp_path / "out",
            tmp_path / "figures",
            inference_method="smc",
            show_plots=False,
        )
    assert not (tmp_path / "out").exists()


def test_disabled_exports_do_not_create_output_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    result = growth_analysis.run_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        metrics=("FDE",),
        show_plots=False,
        save_plots=False,
        save_csv=False,
    )
    assert not result.fits.empty
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "figures").exists()


def test_plots_are_not_saved_by_default_when_display_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    monkeypatch.setattr(
        growth_analysis.growth_plotting,
        "plot_growth_analysis",
        lambda *args, **kwargs: pytest.fail("Plotting must be opt-in without display"),
    )
    result = growth_analysis.run_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        tmp_path / "figures",
        metrics=("FDE",),
        show_plots=False,
        save_csv=False,
    )
    assert not result.figures
    assert not (tmp_path / "figures").exists()


def test_plot_export_remains_available_to_the_shared_plotting_api(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    figures = tmp_path / "figures"
    result = growth_analysis.run_growth_analysis(
        tmp_path / "input",
        tmp_path / "out",
        figures,
        metrics=("FDE",),
        show_plots=False,
        save_plots=True,
        save_csv=False,
        plot_language="de",
        plot_types=("empirical", "power_fit"),
    )
    assert len(result.figures) == len(list(figures.glob("*.png"))) == 2
    assert any(
        figure.get_label().startswith("power_fit_fde_range_3_")
        for figure, _axis in result.figures
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--save-csv"],
        ["--save-plots"],
        ["--no-save-csv"],
        ["--no-save-plots"],
        ["--output-dir", "unused"],
        ["--figure-dir", "unused"],
    ],
)
def test_growth_script_cli_has_no_export_options(tmp_path, monkeypatch, arguments):
    monkeypatch.setattr(
        growth_data,
        "read_growth_data",
        lambda _: pytest.fail("Removed options must be rejected before data loading"),
    )
    with pytest.raises(SystemExit) as error:
        growth_analysis.run_configured_analysis(
            argv=arguments, input_dir=tmp_path, inference_method="imm"
        )
    assert error.value.code == 2
