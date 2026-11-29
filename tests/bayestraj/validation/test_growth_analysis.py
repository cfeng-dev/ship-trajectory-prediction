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


def test_both_entrypoints_export_shared_reference_summary_without_inference(
    tmp_path, monkeypatch
):
    source = tmp_path / "saved"
    source.mkdir()
    summary = known_data().curves.rename(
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
    for name in ("error", "uncertainty"):
        script = runpy.run_path(
            root / f"scripts/error_growth_analysis/analyze_{name}_growth.py"
        )
        settings = script["main"].__globals__
        for key, value in (
            ("INPUT_DIR", source),
            ("OUTPUT_DIR", output),
            ("FIGURE_DIR", figures),
            ("UNCERTAINTY_INPUT_DIRS", ()),
        ):
            monkeypatch.setitem(settings, key, value)
        with pytest.warns(UserWarning, match="aggregated"):
            result = script["main"](["--no-show"])
        assert not result.figures
        assert (output / f"{name}_growth_fit_summary.csv").is_file()
    references = pd.read_csv(output / "reference_function_comparison.csv")
    assert set(references.analysis) == {"error", "uncertainty"}
    assert references.fit_function.eq("reference_power").all()
    assert not figures.exists()
    assert not (source / "metadata.json").exists()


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


def test_cli_saves_plots_only_when_explicitly_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(growth_data, "read_growth_data", lambda _path: known_data())
    figures = tmp_path / "figures"
    result = growth_analysis.run_configured_analysis(
        argv=["--no-show", "--save-plots", "--plot-types", "empirical", "power_fit"],
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "out",
        figure_dir=figures,
        metrics=("FDE",),
        show_plots=True,
        save_plots=False,
        save_csv=False,
        plot_language="de",
    )
    assert len(result.figures) == len(list(figures.glob("*.png"))) == 2
    assert any(
        figure.get_label().startswith("power_fit_fde_range_3_")
        for figure, _axis in result.figures
    )
