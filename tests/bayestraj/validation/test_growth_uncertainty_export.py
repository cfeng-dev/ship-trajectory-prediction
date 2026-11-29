"""Predictive uncertainty exports preserve paired draws and endpoint semantics."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bayestraj.forecasting.bayesian_ctrv import RollingExperimentConfig
from bayestraj.models.bayesian_ctrv import BayesianCTRVPriors
from bayestraj.validation import imm_workflow, prediction_horizons

OPTIONAL_COLUMNS = (
    "position_cov_xx_m2",
    "position_cov_xy_m2",
    "position_cov_yy_m2",
    "position_sigma_m",
    "uncertainty_source",
)


def _uncertainty():
    return importlib.import_module("bayestraj.validation.position_uncertainty")


def test_paired_covariance_preserves_xy_dependence_and_draw_spread():
    covariance = _uncertainty().predictive_position_covariances(
        [[0, 0], [2, 4], [4, 8]], [[0, 0], [4, 8], [8, 16]]
    )
    np.testing.assert_allclose(covariance, [[[4, 8], [8, 16]], [[16, 32], [32, 64]]])


def test_weighted_covariance_uses_effective_unbiased_denominator():
    covariance = _uncertainty().predictive_position_covariances(
        [[0, 0], [2, 4], [4, 8]],
        [[0, 0], [4, 8], [8, 16]],
        weights=[1, 2, 1],
    )
    np.testing.assert_allclose(
        covariance, [[[3.2, 6.4], [6.4, 12.8]], [[12.8, 25.6], [25.6, 51.2]]]
    )


def test_forecast_weights_apply_only_to_explicitly_weighted_predictive_draws():
    x = np.array([[0], [2], [4]])
    y = np.array([[0], [4], [8]])

    class Fit:
        weights = [1, 0, 0]  # Filter weights cannot be reapplied to resampled draws.

        def stan_variable(self, name):
            return {"x_prediction": x, "y_prediction": y}[name]

    table = pd.DataFrame({"horizon_step": [1]})
    _uncertainty().attach_predictive_position_covariance(table, Fit())
    np.testing.assert_allclose(table[["cov_xx", "cov_xy", "cov_yy"]], [[4, 8, 16]])
    fit = Fit()
    fit.prediction_sample_weights = [1, 2, 1]
    _uncertainty().attach_predictive_position_covariance(table, fit)
    np.testing.assert_allclose(
        table[["cov_xx", "cov_xy", "cov_yy"]], [[3.2, 6.4, 12.8]]
    )


@pytest.mark.parametrize(
    "weights", [[-1, 2, 1], [0, 0, 0], [1, np.nan, 1], [1, 2], [1, 0, 0]]
)
def test_covariance_rejects_invalid_or_single_effective_draw_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        _uncertainty().predictive_position_covariances(
            [[0], [2], [4]], [[0], [4], [8]], weights=weights
        )


def _scored_forecast(method):
    errors = np.array([1.0, 2.0, 3.0])
    return pd.DataFrame(
        {
            "window_index": 0,
            "forecast_origin_seconds": 100.0,
            "horizon_step": [1, 2, 3],
            "horizon_seconds": [2.6, 5.4, 8.1],
            "prediction_count": 3,
            "observation_count": 2,
            "configured_observation_count": 7 if method in {"vi", "mcmc"} else np.nan,
            "x_actual": 0.0,
            "y_actual": 0.0,
            "x_mean": errors,
            "y_mean": 0.0,
            "x_median": errors,
            "y_median": 0.0,
            "point_estimate": "mean",
            "position_error_m": errors,
            "energy_score_m": errors / 2,
            "negative_log_predictive_density": errors + 1,
            "prediction_radius_m": 5.0,
            "radial_covered": True,
            "mean_marginal_interval_width_m": 6.0,
            "joint_covered_50": [True, False, False],
            "joint_covered_90": True,
            "converged": True if method == "vi" else None,
            "mcmc_diagnostics_ok": True if method == "mcmc" else None,
            "inference_method": method,
            "model_variant": "imm" if method == "imm" else "bayesian",
            "fit_runtime_seconds": 0.1,
            "cov_xx": [4.0, 9.0, 16.0],
            "cov_xy": [-1.0, 2.0, 3.0],
            "cov_yy": [5.0, 16.0, 9.0],
        }
    )


def _experiment(method):
    return RollingExperimentConfig(
        observation_count=7,
        prediction_count=3,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_method=method,
        inference_seed=42,
    )


@pytest.mark.parametrize("method", ["imm", "smc", "vi", "mcmc"])
def test_optional_prefix_uncertainty_exports_endpoints_without_averaging(method):
    rows = prediction_horizons._forecast_metric_rows(
        _scored_forecast(method), (1, 3), export_uncertainty=True
    )
    np.testing.assert_allclose(rows.position_cov_xx_m2, [4, 16])
    np.testing.assert_allclose(rows.position_cov_xy_m2, [-1, 3])
    np.testing.assert_allclose(rows.position_cov_yy_m2, [5, 9])
    np.testing.assert_allclose(rows.position_sigma_m, [3, 5])
    assert (
        rows.uncertainty_source.tolist()
        == [
            "imm_analytic_mixture"
            if method == "imm"
            else "posterior_predictive_samples"
        ]
        * 2
    )
    np.testing.assert_allclose(rows.ade_m, [1, 2])
    np.testing.assert_allclose(rows.rmse_m, [1, np.sqrt(14 / 3)])


def test_default_prefix_metrics_keep_existing_schema_even_when_covariance_exists():
    rows = prediction_horizons._forecast_metric_rows(_scored_forecast("imm"), (1, 3))
    assert tuple(rows.columns) == prediction_horizons.COMPACT_METRIC_COLUMNS
    assert not set(OPTIONAL_COLUMNS).intersection(rows.columns)


@pytest.mark.parametrize("method", ["imm", "smc"])
def test_uncertainty_export_requires_compact_format_before_running_inference(
    tmp_path, monkeypatch, method
):
    def unexpected_evaluation(**kwargs):
        pytest.fail("Unsupported export settings must be rejected before inference")

    common = dict(
        data_file=tmp_path / "trajectory.csv",
        output_dir=tmp_path / "results",
        prediction_counts=(1, 3),
        export_uncertainty=True,
        argv=[],
    )
    with pytest.raises(ValueError, match="compact=True"):
        if method == "imm":
            monkeypatch.setattr(
                imm_workflow, "run_imm_evaluation", unexpected_evaluation
            )
            prediction_horizons.run_imm_prediction_horizon_evaluation(
                imm_python=tmp_path / "backend.py", **common
            )
        else:
            monkeypatch.setattr(
                prediction_horizons.bayesian_workflow,
                "run_bayesian_ctrv_evaluation",
                unexpected_evaluation,
            )
            prediction_horizons.run_prediction_horizon_evaluation(
                experiment=_experiment(method), priors=BayesianCTRVPriors(), **common
            )


@pytest.mark.parametrize("method", ["imm", "smc", "vi", "mcmc"])
@pytest.mark.parametrize("export_uncertainty", [False, True])
def test_compact_uncertainty_csv_roundtrip_is_optional(
    tmp_path, monkeypatch, method, export_uncertainty
):
    data_file = tmp_path / "trajectory.csv"
    data_file.write_text("time,x,y\n0,0,0\n1,1,0\n", encoding="utf-8")

    def evaluate(**kwargs):
        kwargs["on_forecast"](_scored_forecast(method))
        return pd.DataFrame(), None

    common = dict(
        data_file=data_file,
        output_dir=tmp_path / "results",
        prediction_counts=(1, 3),
        compact=True,
        export_uncertainty=export_uncertainty,
        argv=[],
    )
    if method == "imm":
        monkeypatch.setattr(imm_workflow, "run_imm_evaluation", evaluate)
        outputs = prediction_horizons.run_imm_prediction_horizon_evaluation(
            imm_python=tmp_path / "backend.py", **common
        )
    else:
        monkeypatch.setattr(
            prediction_horizons.bayesian_workflow,
            "run_bayesian_ctrv_evaluation",
            evaluate,
        )
        outputs = prediction_horizons.run_prediction_horizon_evaluation(
            experiment=_experiment(method),
            priors=BayesianCTRVPriors(),
            **common,
        )
    path = outputs[0]
    record = prediction_horizons._read_metadata(path.parent)[path.name]
    table, read_method, _ = prediction_horizons._read_compact_metrics(path, record)
    assert read_method == method
    assert record["export_uncertainty"] is export_uncertainty
    if export_uncertainty:
        np.testing.assert_allclose(table.position_sigma_m, [3, 5])
    else:
        assert tuple(table.columns) == prediction_horizons.COMPACT_METRIC_COLUMNS
    assert prediction_horizons.read_prediction_horizon_evaluations(path.parent)


def test_imm_uncertainty_uses_analytic_covariance_without_forecast_samples():
    forecast = SimpleNamespace(
        position_means=np.zeros((3, 2)),
        position_covariances=np.array(
            [[[4, -1], [-1, 5]], [[9, 2], [2, 16]], [[16, 3], [3, 9]]]
        ),
        mode_probabilities=np.tile([0.2, 0.5, 0.3], (3, 1)),
        time_seconds=np.array([102.6, 105.4, 108.1]),
    )
    table, _ = imm_workflow._evaluate_forecast(
        forecast,
        credible_interval=0.9,
        forecast_median_positions=np.zeros((3, 2)),
        reference=SimpleNamespace(x_meters=np.zeros(5), y_meters=np.zeros(5)),
        specification=SimpleNamespace(
            prediction_count=3,
            observation_count=2,
            forecast_start_index=2,
            window_index=0,
            start_index=0,
        ),
        forecast_origin_time=100,
        forecast_origin_position=[0, 0],
        forecast_runtime_seconds=0.1,
    )
    rows = prediction_horizons._forecast_metric_rows(
        table, (1, 3), export_uncertainty=True
    )
    np.testing.assert_allclose(rows.position_sigma_m, [3, 5])
    assert rows.uncertainty_source.eq("imm_analytic_mixture").all()


@pytest.mark.parametrize("source", ["processed", "associated"])
def test_real_smc_optional_uncertainty_export_keeps_default_metrics(tmp_path, source):
    path = tmp_path / "trajectory.csv"
    data = pd.DataFrame(
        {"time": [0, 2.6, 5.3, 7.9, 10.6], "x": [0, 1, 2, 3, 4], "y": 0}
    )
    if source == "associated":
        data["cycle_counter"] = np.arange(1, 6)
        data["detection_id"] = 1
        data["cov_xx"] = 2.0
        data["cov_xy"] = 0.25
        data["cov_yy"] = 1.0
        data["ground_truth_x"] = data.x + 3
        data["ground_truth_y"] = 0.0
    data.to_csv(path, index=False)
    common = dict(
        data_file=path,
        prediction_counts=(1, 2, 3),
        experiment=_experiment("smc"),
        priors=BayesianCTRVPriors(),
        compact=True,
        max_windows=1,
        argv=["--no-student-t-scores"],
    )
    default_path = prediction_horizons.run_prediction_horizon_evaluation(
        output_dir=tmp_path / "default", **common
    )[0]
    optional_path = prediction_horizons.run_prediction_horizon_evaluation(
        output_dir=tmp_path / "optional", export_uncertainty=True, **common
    )[0]
    default = pd.read_csv(default_path)
    optional = pd.read_csv(optional_path)
    pd.testing.assert_frame_equal(
        default.drop(columns="fit_runtime_seconds"),
        optional[list(default.columns)].drop(columns="fit_runtime_seconds"),
    )
    assert optional.position_sigma_m.gt(0).all()
    np.testing.assert_allclose(
        optional.position_sigma_m,
        np.sqrt(optional.position_cov_xx_m2 + optional.position_cov_yy_m2),
    )
    assert optional.uncertainty_source.eq("posterior_predictive_samples").all()


@pytest.mark.parametrize("method", ["imm", "smc", "vi", "mcmc"])
def test_forecast_script_header_enables_uncertainty_export(
    tmp_path, monkeypatch, method
):
    import runpy

    root = Path(__file__).resolve().parents[3]
    script = (
        root / "scripts" / "forecast_evaluation" / f"evaluate_{method}_forcast_steps.py"
    )
    namespace = runpy.run_path(script)
    settings = namespace["main"].__globals__
    monkeypatch.setitem(settings, "OUTPUT_DIR", tmp_path)
    monkeypatch.setitem(settings, "EXPORT_UNCERTAINTY", True)
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return ()

    function = (
        "run_imm_prediction_horizon_evaluation"
        if method == "imm"
        else "run_prediction_horizon_evaluation"
    )
    monkeypatch.setattr(prediction_horizons, function, run)
    namespace["main"]([])
    assert calls[0]["export_uncertainty"] is True
