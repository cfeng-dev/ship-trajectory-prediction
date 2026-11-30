"""Forecast-prefix exports compare horizons on one complete origin cohort."""

import dataclasses
import importlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import ResizeEvent

from bayestraj.forecasting.bayesian_ctrv import RollingExperimentConfig
from bayestraj.models.bayesian_ctrv import BayesianCTRVPriors
from bayestraj.validation import comparison, runtime_plotting

ROOT = Path(__file__).resolve().parents[3]


def _module():
    return importlib.import_module("bayestraj.validation.prediction_horizons")


def _experiment():
    return RollingExperimentConfig(
        observation_count=10,
        prediction_count=3,
        position_noise_std_m=0.0,
        position_noise_seed=2026,
        inference_seed=42,
    )


def _predictions(method, observation_count=10):
    rows = []
    for window, count in enumerate((3, 3, 2, 1)):
        for step in range(1, count + 1):
            actual = float(10 * window + step)
            error = float((window + 1) * step)
            rows.append(
                dict(
                    window_index=window,
                    forecast_origin_seconds=100.0 + 10 * window,
                    horizon_step=step,
                    horizon_seconds=(2.6, 5.4, 8.1)[step - 1],
                    prediction_count=count,
                    observation_count=window + 2,
                    configured_observation_count=(
                        observation_count if method in {"vi", "mcmc"} else np.nan
                    ),
                    x_actual=actual,
                    y_actual=0.0,
                    x_mean=actual + error,
                    y_mean=0.0,
                    x_median=actual + error,
                    y_median=0.0,
                    point_estimate="mean",
                    position_error_m=error,
                    energy_score_m=error / 2,
                    negative_log_predictive_density=error + 1,
                    student_t_energy_score_m=error / 3,
                    student_t_negative_log_predictive_density=error + 0.5,
                    prediction_radius_m=5.0,
                    radial_covered=True,
                    joint_covered_50=step == 1,
                    joint_covered_90=True,
                    mean_marginal_interval_width_m=6.0,
                    inference_mode="batch" if method in {"vi", "mcmc"} else "online",
                    inference_method=method,
                    model_variant="bayesian",
                    converged=True if method == "vi" else None,
                    mcmc_diagnostics_ok=True if method == "mcmc" else None,
                    is_prior_predictive=False,
                    fit_runtime_seconds=0.1 * (window + 1),
                    time=pd.Timestamp("2026-01-01", tz="UTC"),
                )
            )
    return pd.DataFrame(rows)


def test_compact_metrics_preserve_real_horizons_and_prefix_definitions():
    points = _predictions("vi", 7).query("window_index == 0")
    points = points.assign(reference_source="observations")
    rows = _module()._forecast_metric_rows(points, (1, 2, 3))
    assert rows["reference_source"].eq("observations").all()
    assert rows["horizon_steps"].tolist() == [1, 2, 3]
    assert rows["horizon_seconds"].tolist() == [2.6, 5.4, 8.1]
    np.testing.assert_allclose(rows["ade_m"], [1, 1.5, 2])
    np.testing.assert_allclose(rows["fde_m"], [1, 2, 3])
    np.testing.assert_allclose(rows["rmse_m"], np.sqrt([1, 2.5, 14 / 3]))
    np.testing.assert_allclose(rows["energy_score_m"], [0.5, 0.75, 1])
    np.testing.assert_allclose(rows["negative_log_predictive_density"], [2, 2.5, 3])
    np.testing.assert_allclose(rows["joint_coverage_50"], [1, 0.5, 1 / 3])
    np.testing.assert_allclose(rows["joint_coverage_90"], 1)
    assert rows["fit_runtime_seconds"].eq(0.1).all()
    assert rows["runtime_prediction_count"].eq(3).all()
    assert "x_actual" not in rows and "x_mean" not in rows


def _run_compact(tmp_path, monkeypatch, method, *, fail=False):
    module = _module()
    directory = tmp_path / "results"
    data_file = tmp_path / "trajectory.csv"
    data_file.write_text("time,x,y\n0,0,0\n1,1,0\n", encoding="utf-8")
    filename = module._filename(method, 7)
    points = _predictions(method, 7)
    points["model_variant"] = "imm" if method == "imm" else "bayesian"
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        assert kwargs["retain_predictions"] is False
        assert kwargs["complete_forecasts_only"] is True
        assert kwargs["options"].prediction_count == 3
        for index in (0, 1):
            if index:
                saved = pd.read_csv(directory / filename)
                assert saved["horizon_steps"].tolist() == [1, 2, 3]
                assert saved["window_index"].eq(0).all()
                if fail:
                    raise RuntimeError("next fit failed")
            kwargs["on_forecast"](points.query("window_index == @index").copy())
        return pd.DataFrame(), None

    workflow = module.imm_workflow if method == "imm" else module.bayesian_workflow
    function = (
        "run_imm_evaluation" if method == "imm" else "run_bayesian_ctrv_evaluation"
    )
    monkeypatch.setattr(workflow, function, evaluate)
    common = dict(
        data_file=data_file,
        output_dir=directory,
        prediction_counts=(1, 2, 3),
        compact=True,
        argv=[],
    )

    def run():
        if method == "imm":
            return module.run_imm_prediction_horizon_evaluation(
                imm_python=tmp_path / "backend.py", **common
            )
        return module.run_prediction_horizon_evaluation(
            experiment=dataclasses.replace(
                _experiment(), inference_method=method, observation_count=7
            ),
            priors=BayesianCTRVPriors(),
            **common,
        )

    if fail:
        with pytest.raises(RuntimeError, match="next fit failed"):
            run()
    else:
        assert run() == (directory / filename,)
    return module, directory / filename, calls


@pytest.mark.parametrize("method", ["imm", "smc", "vi", "mcmc"])
@pytest.mark.parametrize("fail", [False, True])
def test_compact_csv_is_available_after_each_forecast_even_when_next_fit_fails(
    tmp_path, monkeypatch, method, fail
):
    module, path, calls = _run_compact(tmp_path, monkeypatch, method, fail=fail)
    saved = pd.read_csv(path)
    assert len(calls) == 1
    assert len(saved) == (3 if fail else 6)
    assert saved["inference_method"].eq(method).all()
    assert saved["horizon_seconds"].tolist() == [2.6, 5.4, 8.1] * (1 if fail else 2)
    assert not list(path.parent.glob("forecast_step_*"))
    record = module._read_metadata(path.parent)[path.name]
    assert record["status"] == ("interrupted" if fail else "complete")
    assert record["completed_forecast_count"] == (1 if fail else 2)


def test_compact_comparison_matches_point_exports_and_uses_four_files(
    tmp_path, monkeypatch
):
    module = _module()
    for method in ("imm", "smc", "vi", "mcmc"):
        _run_compact(tmp_path, monkeypatch, method)
    directory = tmp_path / "results"
    models = module.read_prediction_horizon_evaluations(directory)
    assert list(models) == [
        "IMM",
        "Bayesian CTRV (SMC)",
        "Bayesian CTRV (VI, T=7)",
        "Bayesian CTRV (MCMC, T=7)",
    ]
    assert len(list(directory.glob("*.csv"))) == 4
    for method, table in zip(
        ("imm", "smc", "vi", "mcmc"), models.values(), strict=True
    ):
        points = _predictions(method, 7).query("window_index < 2")
        for count in (1, 2, 3):
            prefix = points.loc[points.horizon_step <= count]
            result = table.loc[table.prediction_count == count].iloc[0]
            assert result.ade_m == pytest.approx(prefix.position_error_m.mean())
            assert result.rmse_m == pytest.approx(
                np.sqrt(np.mean(prefix.position_error_m**2))
            )
            assert result.fde_m == pytest.approx(
                prefix.groupby("window_index").tail(1).position_error_m.mean()
            )
            assert result.mean_horizon_seconds == pytest.approx(
                [2.6, 5.4, 8.1][count - 1]
            )
            assert result.window_count == 2 and result.forecast_count == 2 * count
    compared = module.run_prediction_horizon_comparison(
        directory, show=False, show_summary_table=False, output_dir=tmp_path / "figures"
    )
    assert list(compared) == list(models)
    assert (directory / module.FORECAST_SUMMARY_FILENAME).is_file()
    assert list((tmp_path / "figures").glob("*.png"))


@pytest.mark.parametrize("maximum", [3, 100])
def test_real_smc_streaming_evaluation_keeps_only_complete_horizons(tmp_path, maximum):
    module = _module()
    data_file = tmp_path / "trajectory.csv"
    length = maximum + 3
    times = np.r_[0, np.cumsum(np.resize([2.6, 2.7, 2.6], length - 1))]
    pd.DataFrame({"time": times, "x": np.arange(length), "y": np.zeros(length)}).to_csv(
        data_file, index=False
    )
    outputs = module.run_prediction_horizon_evaluation(
        data_file=data_file,
        output_dir=tmp_path / "results",
        prediction_counts=tuple(range(1, maximum + 1)),
        experiment=_experiment(),
        priors=BayesianCTRVPriors(),
        compact=True,
        argv=["--no-student-t-scores"],
    )
    saved = pd.read_csv(outputs[0])
    assert len(saved) == 2 * maximum
    np.testing.assert_allclose(saved.forecast_origin_seconds.unique(), [2.6, 5.3])
    np.testing.assert_allclose(
        saved.horizon_seconds,
        np.r_[times[2 : maximum + 2] - times[1], times[3 : maximum + 3] - times[2]],
    )
    assert saved.groupby("window_index").size().tolist() == [maximum, maximum]
    summary = module.read_prediction_horizon_evaluations(tmp_path / "results")[
        "Bayesian CTRV (SMC)"
    ]
    assert summary.iloc[0].mean_horizon_seconds == pytest.approx(2.65)
    assert summary.iloc[0].min_horizon_seconds == pytest.approx(2.6)
    assert summary.iloc[0].max_horizon_seconds == pytest.approx(2.7)


def test_compact_metrics_evaluate_one_hundred_horizons_from_one_forecast():
    points = pd.concat(
        [_predictions("vi", 7).query("window_index == 0").iloc[:1]] * 100,
        ignore_index=True,
    )
    points["horizon_step"] = np.arange(1, 101)
    points["horizon_seconds"] = np.cumsum(np.tile([2.6, 2.7], 50))
    points["prediction_count"] = 100
    points["position_error_m"] = np.arange(1, 101, dtype=float)
    points["x_mean"] = points["x_actual"] + points["position_error_m"]
    points["x_median"] = points["x_mean"]
    rows = _module()._forecast_metric_rows(points, tuple(range(1, 101)))
    assert len(rows) == 100
    assert rows.horizon_steps.tolist() == list(range(1, 101))
    assert rows.iloc[-1].ade_m == 50.5
    assert rows.iloc[-1].fde_m == 100
    assert rows.iloc[-1].horizon_seconds == pytest.approx(265)
    assert rows.iloc[-1].rmse_m == pytest.approx(
        np.sqrt(np.mean(np.arange(1, 101) ** 2))
    )


def test_compact_comparison_ignores_legacy_folders_and_checks_integrity(
    tmp_path, monkeypatch
):
    module, path, _ = _run_compact(tmp_path, monkeypatch, "vi")
    folder = path.parent / "forecast_step_01"
    folder.mkdir()
    (folder / "old.csv").write_text("invalid legacy file", encoding="utf-8")
    models = module.read_prediction_horizon_evaluations(path.parent)
    assert list(models) == ["Bayesian CTRV (VI, T=7)"]
    path.write_text(
        path.read_text(encoding="utf-8").replace("2.6", "2.5"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="metadata"):
        module.read_prediction_horizon_evaluations(path.parent)


def test_interleaved_methods_preserve_each_others_metadata(tmp_path, monkeypatch):
    module = _module()
    data_file = tmp_path / "trajectory.csv"
    data_file.write_text("time,x,y\n0,0,0\n1,1,0\n", encoding="utf-8")

    def evaluate(**kwargs):
        points = _predictions("mcmc", 7)
        kwargs["on_forecast"](points.query("window_index == 0"))
        _run_compact(tmp_path, monkeypatch, "vi")
        kwargs["on_forecast"](points.query("window_index == 1"))
        return pd.DataFrame(), None

    monkeypatch.setattr(
        module.bayesian_workflow, "run_bayesian_ctrv_evaluation", evaluate
    )
    module.run_prediction_horizon_evaluation(
        data_file=data_file,
        output_dir=tmp_path / "results",
        prediction_counts=(1, 2, 3),
        experiment=dataclasses.replace(
            _experiment(), inference_method="mcmc", observation_count=7
        ),
        priors=BayesianCTRVPriors(),
        compact=True,
        argv=[],
    )
    records = module._read_metadata(tmp_path / "results")
    assert records["bayesian_ctrv_vi_07.csv"]["status"] == "complete"
    assert records["bayesian_ctrv_mcmc_07.csv"]["status"] == "complete"
    assert all(record["completed_forecast_count"] == 2 for record in records.values())


def test_compact_metadata_updates_do_not_create_a_lock_file(tmp_path):
    module = _module()
    record = {"status": "running", "completed_forecast_count": 1}
    module._store_compact_record(tmp_path, "imm.csv", record)
    assert module._read_metadata(tmp_path) == {"imm.csv": record}
    assert {path.name for path in tmp_path.iterdir()} == {
        module.FORECAST_METADATA_FILENAME
    }


def test_parallel_metadata_writers_preserve_all_method_records_without_lock_file(
    tmp_path,
):
    from concurrent.futures import ThreadPoolExecutor

    module = _module()
    records = {
        f"method_{index}.csv": {"completed_forecast_count": index} for index in range(8)
    }
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = [
            workers.submit(module._store_compact_record, tmp_path, filename, record)
            for filename, record in records.items()
        ]
        for job in jobs:
            job.result(timeout=20)
    assert module._read_metadata(tmp_path) == records
    assert not (tmp_path / ".forecast_steps_metadata.lock").exists()


@pytest.mark.parametrize("wait_result", [0, 0x80])
def test_windows_metadata_mutex_releases_handles_on_write_failure(
    monkeypatch, wait_result
):
    import ctypes

    kernel = SimpleNamespace(
        CreateMutexW=Mock(return_value=123),
        WaitForSingleObject=Mock(return_value=wait_result),
        ReleaseMutex=Mock(return_value=True),
        CloseHandle=Mock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    with pytest.raises(OSError, match="write failed"):
        with _module()._windows_metadata_mutex("Local\\test-forecast-metadata"):
            raise OSError("write failed")
    kernel.ReleaseMutex.assert_called_once_with(123)
    kernel.CloseHandle.assert_called_once_with(123)


def test_windows_metadata_mutex_closes_unacquired_handle_on_timeout(monkeypatch):
    import ctypes

    kernel = SimpleNamespace(
        CreateMutexW=Mock(return_value=123),
        WaitForSingleObject=Mock(return_value=0x102),
        ReleaseMutex=Mock(return_value=True),
        CloseHandle=Mock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    with pytest.raises(TimeoutError, match="metadata"):
        with _module()._windows_metadata_mutex("Local\\test-forecast-metadata"):
            pytest.fail("A timed-out writer must not enter the metadata update")
    kernel.ReleaseMutex.assert_not_called()
    kernel.CloseHandle.assert_called_once_with(123)


def test_compact_comparison_aligns_interrupted_and_complete_runs(tmp_path, monkeypatch):
    module, _, _ = _run_compact(tmp_path, monkeypatch, "vi", fail=True)
    _run_compact(tmp_path, monkeypatch, "mcmc")
    with pytest.warns(UserWarning, match="common.*origins"):
        models = module.read_prediction_horizon_evaluations(tmp_path / "results")
    assert len(models) == 2
    for table in models.values():
        assert table.window_count.eq(1).all()
        assert table.forecast_count.tolist() == [1, 2, 3]
        np.testing.assert_allclose(table.ade_m, [1, 1.5, 2])


def _copy_compact_csvs(source, destination):
    destination.mkdir()
    for path in source.glob("*.csv"):
        (destination / path.name).write_bytes(path.read_bytes())


def test_compact_exports_use_metadata_json_filename(tmp_path, monkeypatch):
    _, path, _ = _run_compact(tmp_path, monkeypatch, "vi")
    assert (path.parent / "metadata.json").is_file()
    assert not (path.parent / "forecast_steps_metadata.json").exists()


@pytest.mark.parametrize("method", ["imm", "smc", "vi", "mcmc"])
def test_existing_compact_csvs_without_reference_source_remain_readable(
    tmp_path, monkeypatch, method
):
    module, path, _ = _run_compact(tmp_path, monkeypatch, method)
    expected = module.read_prediction_horizon_evaluations(path.parent)
    data = pd.read_csv(path).drop(columns="reference_source")
    legacy = tmp_path / "legacy_csvs"
    legacy.mkdir()
    data.to_csv(legacy / path.name, index=False)
    actual = module.read_prediction_horizon_evaluations(legacy)
    for label in expected:
        pd.testing.assert_frame_equal(actual[label], expected[label])


def test_compact_comparison_works_with_csvs_alone(tmp_path, monkeypatch):
    module = _module()
    for method in ("imm", "smc", "vi", "mcmc"):
        _run_compact(tmp_path, monkeypatch, method)
    expected = module.read_prediction_horizon_evaluations(tmp_path / "results")
    csv_only = tmp_path / "csv_only"
    _copy_compact_csvs(tmp_path / "results", csv_only)
    plots = []
    monkeypatch.setattr(
        module.runtime_plotting,
        "plot_prediction_horizon_comparison",
        lambda models, **options: plots.append(models) or [],
    )
    actual = module.run_prediction_horizon_comparison(csv_only, show=False)
    assert list(actual) == list(expected)
    for label in expected:
        pd.testing.assert_frame_equal(actual[label], expected[label])
    assert len(plots) == 1
    assert (csv_only / module.FORECAST_SUMMARY_FILENAME).is_file()
    assert not (csv_only / "metadata.json").exists()


def test_compact_comparison_accepts_metadata_for_only_some_models(
    tmp_path, monkeypatch
):
    module = _module()
    for method in ("vi", "mcmc"):
        _run_compact(tmp_path, monkeypatch, method)
    csv_only = tmp_path / "partial_metadata"
    _copy_compact_csvs(tmp_path / "results", csv_only)
    records = module._read_metadata(tmp_path / "results")
    module._write_metadata(
        csv_only, {"bayesian_ctrv_vi_07.csv": records["bayesian_ctrv_vi_07.csv"]}
    )
    models = module.read_prediction_horizon_evaluations(csv_only)
    assert list(models) == ["Bayesian CTRV (VI, T=7)", "Bayesian CTRV (MCMC, T=7)"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("horizon_steps", 1.5),
        ("horizon_seconds", 0),
        ("horizon_seconds", np.nan),
        ("configured_observation_count", 7.5),
        ("inference_method", "unknown"),
        ("point_estimate", "unknown"),
        ("runtime_prediction_count", 99),
        ("joint_coverage_90", 0.0),
    ],
)
def test_csv_only_comparison_still_rejects_invalid_forecast_fields(
    tmp_path, monkeypatch, field, value
):
    module, path, _ = _run_compact(tmp_path, monkeypatch, "vi")
    csv_only = tmp_path / "invalid_csv"
    _copy_compact_csvs(path.parent, csv_only)
    table = pd.read_csv(csv_only / path.name)
    table[field] = table[field].astype(object)
    table.loc[0, field] = value
    table.to_csv(csv_only / path.name, index=False)
    with pytest.raises(ValueError):
        module.read_prediction_horizon_evaluations(csv_only)


@pytest.mark.parametrize(
    "field,value", [("point_estimate", "median"), ("horizon_seconds", 0.01)]
)
def test_csv_only_comparison_still_checks_cross_model_consistency(
    tmp_path, monkeypatch, field, value
):
    module = _module()
    for method in ("vi", "mcmc"):
        _run_compact(tmp_path, monkeypatch, method)
    csv_only = tmp_path / "mismatched_csvs"
    _copy_compact_csvs(tmp_path / "results", csv_only)
    path = csv_only / "bayesian_ctrv_mcmc_07.csv"
    table = pd.read_csv(path)
    if field == "point_estimate":
        table[field] = value
    else:
        table[field] += value
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="point_estimate|horizon_seconds"):
        module.read_prediction_horizon_evaluations(csv_only)


def test_legacy_forecast_metadata_filename_remains_readable(tmp_path, monkeypatch):
    module, path, _ = _run_compact(tmp_path, monkeypatch, "vi")
    legacy = tmp_path / "legacy_metadata"
    _copy_compact_csvs(path.parent, legacy)
    metadata = path.parent / module.FORECAST_METADATA_FILENAME
    (legacy / "forecast_steps_metadata.json").write_bytes(metadata.read_bytes())
    models = module.read_prediction_horizon_evaluations(legacy)
    assert list(models) == ["Bayesian CTRV (VI, T=7)"]


def test_present_invalid_metadata_is_not_silently_ignored(tmp_path, monkeypatch):
    module, path, _ = _run_compact(tmp_path, monkeypatch, "vi")
    (path.parent / "metadata.json").write_text("invalid JSON", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        module.read_prediction_horizon_evaluations(path.parent)


def test_metadata_writer_preserves_legacy_records_when_creating_metadata_json(tmp_path):
    module = _module()
    previous = {"imm.csv": {"completed_forecast_count": 1}}
    legacy = tmp_path / "forecast_steps_metadata.json"
    contents = json.dumps({"version": 1, "evaluations": previous})
    legacy.write_text(contents, encoding="utf-8")
    module._store_compact_record(
        tmp_path, "bayesian_ctrv_vi_07.csv", {"completed_forecast_count": 2}
    )
    assert (tmp_path / "metadata.json").is_file()
    assert module._read_metadata(tmp_path) == {
        **previous,
        "bayesian_ctrv_vi_07.csv": {"completed_forecast_count": 2},
    }
    assert legacy.read_text(encoding="utf-8") == contents


def test_metadata_json_takes_precedence_over_legacy_metadata(tmp_path):
    module = _module()
    current = {"imm.csv": {"completed_forecast_count": 2}}
    module._write_metadata(tmp_path, current)
    (tmp_path / "forecast_steps_metadata.json").write_text(
        json.dumps(
            {"version": 1, "evaluations": {"imm.csv": {"completed_forecast_count": 1}}}
        ),
        encoding="utf-8",
    )
    assert module._read_metadata(tmp_path) == current


def test_metadata_replace_retries_temporary_denial_without_changing_old_json(
    tmp_path, monkeypatch
):
    import time

    module = _module()
    original = {"imm.csv": {"status": "running", "completed_forecast_count": 449}}
    updated = {"imm.csv": {"status": "running", "completed_forecast_count": 450}}
    module._write_metadata(tmp_path, original)
    replace = Path.replace
    attempts, delays = [], []

    def temporarily_locked(source, destination):
        attempts.append(destination)
        assert module._read_metadata(tmp_path) == original
        if len(attempts) < 3:
            raise PermissionError(13, "metadata is temporarily locked")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", temporarily_locked)
    monkeypatch.setattr(time, "sleep", delays.append)
    module._write_metadata(tmp_path, updated)
    assert len(attempts) == 3 and len(delays) == 2
    assert all(0 < delay <= 1 for delay in delays)
    assert module._read_metadata(tmp_path) == updated


def test_metadata_replace_reports_persistent_denial_and_preserves_existing_file(
    tmp_path, monkeypatch
):
    import time

    module = _module()
    original = {"imm.csv": {"status": "complete", "completed_forecast_count": 449}}
    module._write_metadata(tmp_path, original)
    attempts = []

    def permanently_locked(source, destination):
        attempts.append(destination)
        raise PermissionError(13, "metadata is permanently locked")

    monkeypatch.setattr(Path, "replace", permanently_locked)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    with pytest.raises(PermissionError, match="metadata.*permission|metadata.*denied"):
        module._write_metadata(tmp_path, {})
    assert 1 < len(attempts) <= 10
    assert module._read_metadata(tmp_path) == original


def test_metadata_replace_does_not_retry_unrelated_io_errors(tmp_path, monkeypatch):
    import errno
    import time

    module = _module()
    attempts, delays = [], []

    def disk_full(source, destination):
        attempts.append(destination)
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(Path, "replace", disk_full)
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(OSError) as error:
        module._write_metadata(tmp_path, {})
    assert error.value.errno == errno.ENOSPC
    assert len(attempts) == 1 and not delays


def test_temporary_metadata_lock_does_not_repeat_or_drop_imm_forecasts(
    tmp_path, monkeypatch
):
    import time

    module = _module()
    replace = Path.replace
    attempts = []

    def lock_after_first_forecast(source, destination):
        attempts.append(destination)
        if len(attempts) in (3, 4):
            raise PermissionError(13, "metadata is temporarily locked")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", lock_after_first_forecast)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    _, path, calls = _run_compact(tmp_path, monkeypatch, "imm")
    assert len(calls) == 1
    table = pd.read_csv(path)
    assert table.groupby("window_index").size().tolist() == [3, 3]
    assert module._read_metadata(path.parent)[path.name]["status"] == "complete"


def test_interruption_metadata_error_does_not_hide_original_fit_error(
    tmp_path, monkeypatch, caplog
):
    module = _module()
    store = module._store_compact_record

    def lock_interrupt_status(directory, filename, record):
        if record["status"] == "interrupted":
            raise PermissionError(13, "metadata is locked")
        return store(directory, filename, record)

    monkeypatch.setattr(module, "_store_compact_record", lock_interrupt_status)
    _, path, _ = _run_compact(tmp_path, monkeypatch, "imm", fail=True)
    assert len(pd.read_csv(path)) == 3
    assert "metadata" in caplog.text.lower()


def _run(tmp_path, monkeypatch, **overrides):
    module = _module()
    calls = []

    def bayesian(**kwargs):
        calls.append(kwargs)
        options = kwargs["options"]
        return configured_predictions(options.inference_method, options), None

    def configured_predictions(method, options):
        table = _predictions(method, options.observation_count)
        table = table.loc[table["horizon_step"] <= options.prediction_count].copy()
        table["prediction_count"] = np.minimum(
            table["prediction_count"], options.prediction_count
        )
        if options.max_windows is not None:
            table = table.loc[table["window_index"] < options.max_windows]
        return table

    monkeypatch.setattr(
        module.bayesian_workflow, "run_bayesian_ctrv_evaluation", bayesian
    )
    methods = overrides.pop("methods", ("vi", "mcmc"))
    arguments = dict(
        data_file=tmp_path / "trajectory.csv",
        output_dir=tmp_path / "results",
        prediction_counts=(1, 2, 3),
        priors=BayesianCTRVPriors(),
        max_windows=None,
        argv=[],
    )
    arguments.update(overrides)
    outputs = []
    for method in methods:
        current = dataclasses.replace(
            _experiment(),
            inference_method=method,
            observation_count={"vi": 4, "mcmc": 7}.get(method, 10),
        )
        outputs.extend(
            module.run_prediction_horizon_evaluation(experiment=current, **arguments)
        )
    return module, tuple(outputs), calls


def _write_manual_forecasts(directory, method, counts=(1, 2, 3)):
    table = _predictions("vi").drop(columns="configured_observation_count")
    table["inference_method"] = method
    table["inference_mode"] = "online"
    table["model_variant"] = "imm" if method == "imm" else "bayesian"
    table["converged"], table["mcmc_diagnostics_ok"] = None, None
    paths = []
    for count in counts:
        prefix = table.loc[table["horizon_step"] <= count].copy()
        prefix["prediction_count"] = np.minimum(prefix["prediction_count"], count)
        folder = directory / f"forecast_step_{count:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        filename = "imm.csv" if method == "imm" else "bayesian_ctrv_smc.csv"
        path = folder / filename
        prefix.to_csv(path, index=False)
        paths.append(path)
    return paths


def test_manual_smc_and_imm_are_discovered_and_aligned_with_batch_exports(
    tmp_path, monkeypatch
):
    module, outputs, _calls = _run(tmp_path, monkeypatch)
    directory = tmp_path / "results"
    paths = [
        *outputs,
        *_write_manual_forecasts(directory, "imm"),
        *_write_manual_forecasts(directory, "smc"),
    ]
    (directory / "forecast_step_01/summary.csv").write_text("not a forecast")
    (directory / "forecast_step_01/run_associations.csv").write_text("not a forecast")
    pd.DataFrame({"time": [1], "x": [2], "y": [3]}).to_csv(
        directory / "forecast_step_01/observations.csv", index=False
    )
    unrelated = directory / "evaluation"
    unrelated.mkdir()
    (unrelated / "invalid.csv").write_text("not a forecast")
    originals = {path: path.read_bytes() for path in paths}

    with pytest.warns(UserWarning, match="common.*origins"):
        models = module.read_prediction_horizon_evaluations(directory)

    assert list(models) == [
        "IMM",
        "Bayesian CTRV (SMC)",
        "Bayesian CTRV (VI, T=4)",
        "Bayesian CTRV (MCMC, T=7)",
    ]
    for table in models.values():
        assert table["prediction_count"].tolist() == [1, 2, 3]
        assert table["window_count"].tolist() == [2, 2, 2]
        assert table["forecast_count"].tolist() == [2, 4, 6]
    assert models["IMM"]["runtime_prediction_count"].isna().all()
    assert models["Bayesian CTRV (SMC)"]["runtime_prediction_count"].isna().all()
    assert {path: path.read_bytes() for path in paths} == originals


def test_manual_forecasts_work_without_any_metadata(tmp_path):
    _write_manual_forecasts(tmp_path, "smc")
    _write_manual_forecasts(tmp_path, "imm")
    with pytest.warns(UserWarning, match="common.*origins"):
        models = _module().read_prediction_horizon_evaluations(tmp_path)
    assert list(models) == ["IMM", "Bayesian CTRV (SMC)"]
    assert all(table["window_count"].eq(2).all() for table in models.values())


def test_different_automated_run_lengths_use_common_origins_between_models(
    tmp_path, monkeypatch
):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    _run(tmp_path, monkeypatch, methods=("vi",), max_windows=1)
    with pytest.warns(UserWarning, match="common.*origins"):
        models = module.read_prediction_horizon_evaluations(tmp_path / "results")
    assert len(models) == 2
    assert all(table["window_count"].eq(1).all() for table in models.values())
    assert all(
        table["prediction_count"].tolist() == [1, 2, 3] for table in models.values()
    )


@pytest.mark.parametrize("problem", ["count", "reference", "horizon", "no_common"])
def test_manual_forecast_validation_preserves_folder_and_cohort_checks(
    tmp_path, problem
):
    _write_manual_forecasts(tmp_path, "imm")
    paths = _write_manual_forecasts(tmp_path, "smc")
    for path in paths:
        table = pd.read_csv(path)
        if problem == "count":
            if path.parent.name != "forecast_step_02":
                continue
            table = _predictions("vi").assign(
                inference_method="smc", inference_mode="online"
            )
        elif problem == "reference":
            table["x_actual"] += 1
            table["x_mean"] += 1
            table["x_median"] += 1
        elif problem == "horizon":
            table["horizon_seconds"] += 0.1
        else:
            table["forecast_origin_seconds"] += 10000
        table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="prediction_count|reference|horizon|common"):
        _module().read_prediction_horizon_evaluations(tmp_path)


def test_models_require_the_same_available_forecast_steps(tmp_path):
    _write_manual_forecasts(tmp_path, "imm")
    _write_manual_forecasts(tmp_path, "smc", counts=(1, 3))
    with pytest.raises(ValueError, match="same prediction counts"):
        _module().read_prediction_horizon_evaluations(tmp_path)


def test_partial_metadata_cannot_hide_mixed_automated_prefixes(tmp_path, monkeypatch):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    path = tmp_path / "results" / module.FORECAST_METADATA_FILENAME
    content = json.loads(path.read_text())
    content["evaluations"].pop("forecast_step_01/bayesian_ctrv_vi_04.csv")
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="metadata"):
        module.read_prediction_horizon_evaluations(tmp_path / "results")


@pytest.mark.parametrize("value", [True, 1.0])
def test_metadata_prediction_counts_require_integers(tmp_path, monkeypatch, value):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    path = tmp_path / "results" / module.FORECAST_METADATA_FILENAME
    content = json.loads(path.read_text())
    content["evaluations"]["forecast_step_01/bayesian_ctrv_vi_04.csv"][
        "prediction_count"
    ] = value
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="metadata prediction_count"):
        module.read_prediction_horizon_evaluations(tmp_path / "results")


def test_duplicate_manual_configurations_are_not_merged_silently(tmp_path):
    paths = _write_manual_forecasts(tmp_path, "smc")
    pd.read_csv(paths[0]).to_csv(paths[0].parent / "second.CSV", index=False)
    with pytest.raises(ValueError, match="Duplicate model configuration"):
        _module().read_prediction_horizon_evaluations(tmp_path)


def test_forecast_workflows_preserve_unrelated_results_metadata_and_summary(
    tmp_path, monkeypatch
):
    directory = tmp_path / "results"
    directory.mkdir()
    metadata = directory / "other_metadata.json"
    summary = directory / "summary.csv"
    metadata.write_text("unrelated metadata")
    summary.write_text("unrelated summary")
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    monkeypatch.setattr(
        runtime_plotting,
        "plot_prediction_horizon_comparison",
        lambda *args, **kwargs: (),
    )
    module.run_prediction_horizon_comparison(directory, show=False)
    assert metadata.read_text() == "unrelated metadata"
    assert summary.read_text() == "unrelated summary"
    assert (directory / module.FORECAST_METADATA_FILENAME).is_file()
    assert (directory / "forecast_steps_summary.csv").is_file()


def test_evaluation_runs_each_model_once_and_exports_three_compatible_prefixes(
    tmp_path, monkeypatch
):
    module, outputs, calls = _run(tmp_path, monkeypatch)

    assert len(calls) == 2
    assert {call["options"].prediction_count for call in calls} == {3}
    assert all(call["options"].stride == 1 for call in calls)
    assert len(outputs) == 6
    filenames = {
        "bayesian_ctrv_vi_04.csv",
        "bayesian_ctrv_mcmc_07.csv",
    }
    for count in (1, 2, 3):
        directory = tmp_path / "results" / f"forecast_step_{count:02d}"
        assert {path.name for path in directory.iterdir()} == filenames
        models = comparison.read_model_comparison_directory(directory)
        assert len(models) == 2
        for table in models.values():
            assert len(table) == 2 * count
            assert table["prediction_count"].eq(count).all()
            assert table["forecast_origin_seconds"].unique().tolist() == [100, 110]
            assert table["horizon_step"].unique().tolist() == list(range(1, count + 1))
            assert "time" not in table and "forecast_origin_time" not in table
    metadata = json.loads(
        (tmp_path / "results" / module.FORECAST_METADATA_FILENAME).read_text()
    )
    assert len(metadata["evaluations"]) == 6
    assert all(
        record["runtime_prediction_count"] == 3
        for record in metadata["evaluations"].values()
    )
    assert not (tmp_path / "results/forecast_steps_summary.csv").exists()
    assert module is _module()


def test_comparison_recomputes_metrics_without_rerunning_models(tmp_path, monkeypatch):
    module, outputs, calls = _run(tmp_path, monkeypatch)
    originals = {path: path.read_bytes() for path in outputs}

    def forbidden(**kwargs):
        pytest.fail("Saved forecast comparison must not run inference")

    monkeypatch.setattr(
        module.bayesian_workflow, "run_bayesian_ctrv_evaluation", forbidden
    )
    shown = set(plt.get_fignums())
    models = module.run_prediction_horizon_comparison(
        tmp_path / "results", show=False, show_summary_table=True
    )

    assert len(calls) == 2
    assert set(plt.get_fignums()) == shown
    assert len(models) == 2
    assert list(models) == [
        "Bayesian CTRV (VI, T=4)",
        "Bayesian CTRV (MCMC, T=7)",
    ]
    for table in models.values():
        assert table["prediction_count"].tolist() == [1, 2, 3]
        assert table["window_count"].tolist() == [2, 2, 2]
        assert table["forecast_count"].tolist() == [2, 4, 6]
        np.testing.assert_allclose(table["ade_m"], [1.5, 2.25, 3])
        np.testing.assert_allclose(table["fde_m"], [1.5, 3, 4.5])
        np.testing.assert_allclose(table["rmse_m"], np.sqrt([2.5, 6.25, 70 / 6]))
        np.testing.assert_allclose(table["joint_coverage_50"], [1, 0.5, 1 / 3])
        np.testing.assert_allclose(table["mean_horizon_seconds"], [2.6, 5.4, 8.1])
        assert table["runtime_prediction_count"].eq(3).all()
    assert {path: path.read_bytes() for path in outputs} == originals
    saved = pd.read_csv(tmp_path / "results/forecast_steps_summary.csv")
    assert len(saved) == 6 and saved["prediction_count"].unique().tolist() == [1, 2, 3]


@pytest.mark.parametrize("counts", [(), (0,), (-1,), (True,), (1.5,), (1, 1)])
def test_invalid_horizon_counts_fail_before_inference(tmp_path, monkeypatch, counts):
    with pytest.raises(ValueError, match="prediction_counts"):
        _run(tmp_path, monkeypatch, prediction_counts=counts)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    "problem", ["hash", "cohort", "reference", "horizon", "missing"]
)
def test_saved_comparison_rejects_stale_or_incompatible_forecasts(
    tmp_path, monkeypatch, problem
):
    module, outputs, _calls = _run(tmp_path, monkeypatch)
    path = next(
        path
        for path in outputs
        if "forecast_step_02" in str(path) and path.name == "bayesian_ctrv_vi_04.csv"
    )
    table = pd.read_csv(path)
    if problem == "missing":
        table = table.drop(columns="horizon_seconds")
    elif problem == "cohort":
        table = table[table["forecast_origin_seconds"] == 100]
    elif problem == "reference":
        table["x_actual"] += 1
        table["x_mean"] += 1
        table["x_median"] += 1
    elif problem == "horizon":
        table["horizon_seconds"] += 0.1
    else:
        table["position_error_m"] += 1
    table.to_csv(path, index=False)
    if problem != "hash":
        import hashlib

        metadata_path = tmp_path / "results" / module.FORECAST_METADATA_FILENAME
        metadata = json.loads(metadata_path.read_text())
        metadata["evaluations"]["forecast_step_02/bayesian_ctrv_vi_04.csv"][
            "sha256"
        ] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="metadata|origins|reference|horizon|columns"):
        module.read_prediction_horizon_evaluations(tmp_path / "results")


@pytest.mark.parametrize("language", ["de", "en"])
def test_horizon_plots_use_position_counts_and_keep_coverage_nominal_lines(
    tmp_path, monkeypatch, language
):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    models = module.read_prediction_horizon_evaluations(tmp_path / "results")
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models, show=False, show_summary_table=True, plot_language=language
    )
    try:
        assert len(figures) == 7 + len(models)
        for _figure, axis in figures[:7]:
            assert "Position" in axis.get_xlabel() or "position" in axis.get_xlabel()
            for line in axis.lines[: len(models)]:
                np.testing.assert_array_equal(line.get_xdata(), [1, 2, 3])
        for (_figure, axis), nominal in zip(figures[5:7], (50, 90), strict=True):
            np.testing.assert_allclose(axis.lines[-1].get_ydata(), nominal)
        assert all(
            "Runtime" not in axis.get_ylabel() and "Laufzeit" not in axis.get_ylabel()
            for _figure, axis in figures[:7]
        )
        text = runtime_plotting.COMPARISON_PLOT_TEXT[language]
        for figure, axis in figures:
            captions = [
                item for item in figure.texts if text["horizon_note"] in item.get_text()
            ]
            assert len(captions) == 1
            if axis.axison or "T=" in figure._suptitle.get_text():
                assert text["window_note"] in captions[0].get_text()
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            bounds = captions[0].get_window_extent(renderer)
            assert figure.bbox.contains(bounds.x0, bounds.y0)
            assert figure.bbox.contains(bounds.x1, bounds.y1)
            if axis.axison:
                assert axis.xaxis.label.get_window_extent(renderer).y0 > bounds.y1 + 2
            else:
                for cell in axis.tables[0].get_celld().values():
                    assert cell.get_window_extent(renderer).y0 > bounds.y1 + 2
    finally:
        for figure, _axis in figures:
            plt.close(figure)


@pytest.mark.parametrize("language", ["de", "en"])
def test_horizon_time_axis_uses_measured_durations_without_changing_metrics(language):
    models = _forecast_summary_models(2, (1, 2, 3))
    for table in models.values():
        table["mean_horizon_seconds"] = [0.5, 1.8, 3.2]
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models,
        show=False,
        show_summary_table=False,
        horizon_x_axis="seconds",
        plot_language=language,
    )
    try:
        for (_figure, axis), metric in zip(
            figures, runtime_plotting.PREDICTION_HORIZON_METRICS, strict=True
        ):
            assert axis.get_xlabel() == (
                "Vorhersagehorizont [s]"
                if language == "de"
                else "Prediction horizon [s]"
            )
            for table, line in zip(models.values(), axis.lines[:2], strict=True):
                np.testing.assert_allclose(line.get_xdata(), [0.5, 1.8, 3.2])
                multiplier = 100 if metric.startswith("joint_coverage_") else 1
                np.testing.assert_allclose(line.get_ydata(), table[metric] * multiplier)
    finally:
        for figure, _axis in figures:
            plt.close(figure)


@pytest.mark.parametrize("durations", [None, [0.5, np.nan, 3.2], [0.5, 0.0, 3.2]])
def test_time_axis_rejects_missing_or_invalid_durations(durations):
    models = _forecast_summary_models(2, (1, 2, 3))
    if durations is not None:
        for table in models.values():
            table["mean_horizon_seconds"] = durations
    with pytest.raises(ValueError, match="mean_horizon_seconds"):
        runtime_plotting.plot_prediction_horizon_comparison(
            models, show=False, horizon_x_axis="seconds"
        )


def test_horizon_axis_rejects_unknown_units():
    with pytest.raises(ValueError, match="horizon_x_axis"):
        runtime_plotting.plot_prediction_horizon_comparison(
            _forecast_summary_models(2, (1, 2, 3)),
            show=False,
            horizon_x_axis="minutes",
        )


def test_dense_seconds_axis_does_not_overlap_ticks_near_round_endpoints():
    models = _forecast_summary_models(2, tuple(range(1, 101)))
    for table in models.values():
        table["mean_horizon_seconds"] = np.arange(1, 101) * 3 + 0.001
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models, show=False, show_summary_table=False, horizon_x_axis="seconds"
    )
    try:
        for figure, axis in figures:
            assert len(axis.get_xticks()) <= 12
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            bounds = [
                label.get_window_extent(renderer) for label in axis.get_xticklabels()
            ]
            assert all(
                left.x1 + 3 <= right.x0
                for left, right in zip(bounds, bounds[1:], strict=False)
            )
            for line in axis.lines[:2]:
                np.testing.assert_allclose(line.get_xdata()[[0, -1]], [3.001, 300.001])
    finally:
        for figure, _axis in figures:
            plt.close(figure)


def test_comparison_header_selects_seconds_for_the_complete_workflow(
    tmp_path, monkeypatch
):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    script = runpy.run_path(ROOT / "scripts/model_comparison/compare_forcast_steps.py")
    monkeypatch.setitem(script["main"].__globals__, "INPUT_DIR", tmp_path / "results")
    monkeypatch.setitem(script["main"].__globals__, "HORIZON_X_AXIS", "seconds")
    monkeypatch.setitem(script["main"].__globals__, "SHOW_SUMMARY_TABLE", False)
    original_plot = module.runtime_plotting.plot_prediction_horizon_comparison
    captured = []

    def render(models, **options):
        figures = original_plot(models, **{**options, "show": False})
        captured.extend(figures)
        return figures

    monkeypatch.setattr(
        module.runtime_plotting, "plot_prediction_horizon_comparison", render
    )
    try:
        script["main"]()
        assert len(captured) == 7
        for _figure, axis in captured:
            for line in axis.lines[:2]:
                np.testing.assert_allclose(line.get_xdata(), [2.6, 5.4, 8.1])
    finally:
        for figure, _axis in captured:
            plt.close(figure)


@pytest.mark.parametrize("language", ["de", "en"])
@pytest.mark.parametrize("model_count", [2, 4])
@pytest.mark.parametrize("prediction_counts", [(1, 2, 3), (1, 2, 3, 5, 7, 10)])
def test_forecast_summary_configuration_labels_fit_their_cells(
    tmp_path, language, model_count, prediction_counts
):
    models = _forecast_summary_models(model_count, prediction_counts)
    specs = [
        (label, table["inference_method"].iloc[0]) for label, table in models.items()
    ]
    original = {label: table.copy(deep=True) for label, table in models.items()}
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models, show=False, show_summary_table=True, plot_language=language
    )
    try:
        tables = [(figure, axis) for figure, axis in figures if axis.tables]
        assert len(tables) == model_count
        for (figure, axis), (_label, method) in zip(tables, specs, strict=True):
            cells = axis.tables[0].get_celld()
            assert len(cells) == (1 + len(prediction_counts)) * 8
            assert cells[1, 1].get_text().get_text() == "9.830"
            title = figure._suptitle.get_text()
            assert method.upper() in title
            if method in {"vi", "mcmc"}:
                assert f"T={4 if method == 'vi' else 7}" in title
            for position, count in enumerate(prediction_counts, start=1):
                assert cells[position, 0].get_text().get_text() == f"H={count}"
            for width in (figure.get_figwidth(), 9.0):
                figure.set_size_inches(width, figure.get_figheight(), forward=False)
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                _assert_compact_forecast_table_spacing(figure, axis, renderer)
                for cell in cells.values():
                    bounds = cell.get_window_extent(renderer)
                    text_bounds = cell.get_text().get_window_extent(renderer)
                    assert bounds.x0 <= text_bounds.x0 < text_bounds.x1 <= bounds.x1
                    assert (
                        bounds.y0 + 3
                        <= text_bounds.y0
                        < text_bounds.y1
                        <= bounds.y1 - 3
                    )
                    assert cell.get_text().get_fontsize() >= 10
        preview = tmp_path / f"forecast_summary_{language}_{model_count}.png"
        figure.savefig(preview, dpi=120, bbox_inches="tight")
        print(f"FORECAST_TABLE_PREVIEW={preview}")
        for label, table in models.items():
            pd.testing.assert_frame_equal(table, original[label])
    finally:
        for figure, _axis in figures:
            plt.close(figure)


def _assert_compact_forecast_table_spacing(figure, axis, renderer):
    table_bounds = axis.tables[0].get_window_extent(renderer)
    title_bounds = figure._suptitle.get_window_extent(renderer)
    caption = next(item for item in figure.texts if item is not figure._suptitle)
    caption_bounds = caption.get_window_extent(renderer)
    minimum_gap, maximum_gap = renderer.points_to_pixels(np.array([4, 16]))
    assert minimum_gap <= title_bounds.y0 - table_bounds.y1 <= maximum_gap
    assert minimum_gap <= table_bounds.y0 - caption_bounds.y1 <= maximum_gap
    assert figure.bbox.contains(title_bounds.x0, title_bounds.y1)
    assert figure.bbox.contains(caption_bounds.x1, caption_bounds.y0)


def _forecast_summary_models(model_count, prediction_counts):
    specs = [
        ("Bayesian CTRV (VI, T=4)", "vi"),
        ("Bayesian CTRV (MCMC, T=7)", "mcmc"),
    ]
    if model_count == 4:
        specs = [("IMM", "imm"), ("Bayesian CTRV (SMC)", "smc"), *specs]
    return {
        label: pd.DataFrame(
            {
                "prediction_count": [1, 2, 3],
                "inference_method": method,
                "ade_m": [9.830, 10.443, 11.342],
                "fde_m": [9.830, 11.056, 13.139],
                "rmse_m": [12.005, 12.644, 13.594],
                "mean_energy_score_m": [7.179, 7.592, 8.246],
                "mean_negative_log_predictive_density": [6.828, 6.979, 7.184],
                "joint_coverage_50": [0.384, 0.446, 0.499],
                "joint_coverage_90": [0.775, 0.843, 0.881],
            }
        )
        .iloc[np.arange(len(prediction_counts)) % 3]
        .reset_index(drop=True)
        .assign(prediction_count=prediction_counts)
        for label, method in specs
    }


def test_dense_horizon_plots_keep_all_points_with_readable_integer_ticks(tmp_path):
    counts = tuple(range(1, 101))
    models = _forecast_summary_models(4, counts)
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models, show=False, output_dir=tmp_path
    )
    try:
        tables = [(figure, axis) for figure, axis in figures if axis.tables]
        assert len(tables) == 4
        for figure, axis in tables:
            cells = axis.tables[0].get_celld()
            assert len(cells) == 101 * 8
            assert cells[1, 0].get_text().get_text() == "H=1"
            assert cells[100, 0].get_text().get_text() == "H=100"
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            _assert_compact_forecast_table_spacing(figure, axis, renderer)
            for cell in cells.values():
                bounds = cell.get_window_extent(renderer)
                text_bounds = cell.get_text().get_window_extent(renderer)
                assert bounds.y0 + 3 <= text_bounds.y0 < text_bounds.y1 <= bounds.y1 - 3
        assert {path.name for path in tmp_path.glob("metrics_summary_*.png")} == {
            "metrics_summary_imm.png",
            "metrics_summary_bayesian_ctrv_smc.png",
            "metrics_summary_bayesian_ctrv_vi_t_4.png",
            "metrics_summary_bayesian_ctrv_mcmc_t_7.png",
        }
        for figure, axis in figures:
            if axis.tables:
                continue
            for line in axis.lines[:4]:
                np.testing.assert_array_equal(line.get_xdata(), counts)
            ticks = axis.get_xticks()
            assert len(ticks) <= 12
            assert ticks[0] == 1 and ticks[-1] == 100
            np.testing.assert_array_equal(ticks, np.floor(ticks))
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            bounds = [
                label.get_window_extent(renderer) for label in axis.get_xticklabels()
            ]
            assert all(
                left.x1 + 3 <= right.x0
                for left, right in zip(bounds, bounds[1:], strict=False)
            )
    finally:
        for figure, _axis in figures:
            plt.close(figure)


@pytest.mark.parametrize("window_width", [1000, 1886])
@pytest.mark.parametrize("screen_height", [1080, 3000])
def test_forecast_table_keeps_readable_rows_in_a_short_tk_window(
    tmp_path, monkeypatch, window_width, screen_height
):
    models = _forecast_summary_models(2, tuple(range(1, 31)))
    figures = runtime_plotting.plot_prediction_horizon_comparison(models, show=False)
    try:
        figure, axis = figures[-1]
        canvas = figure.canvas

        def backend_resize(event):
            figure.set_size_inches(
                event.width / figure.dpi, event.height / figure.dpi, forward=False
            )
            ResizeEvent("resize_event", canvas)._process()
            canvas.draw()

        bindings = {"<Configure>": backend_resize}
        widget = Mock()
        widget.winfo_screenheight.return_value = screen_height
        widget.bind.side_effect = lambda name, callback: bindings.update(
            {name: callback}
        )
        scrollbar_factory = Mock()
        monkeypatch.setitem(
            sys.modules,
            "tkinter",
            SimpleNamespace(ttk=SimpleNamespace(Scrollbar=scrollbar_factory)),
        )
        monkeypatch.setattr(canvas, "get_tk_widget", lambda: widget, raising=False)
        monkeypatch.setattr(canvas, "resize", backend_resize, raising=False)
        monkeypatch.setattr(plt, "show", lambda: None)

        runtime_plotting._show_comparison_figure(figure)
        bindings["<Configure>"](SimpleNamespace(width=window_width, height=829))

        renderer = canvas.get_renderer()
        for cell in axis.tables[0].get_celld().values():
            bounds = cell.get_window_extent(renderer)
            text_bounds = cell.get_text().get_window_extent(renderer)
            assert bounds.y0 + 3 <= text_bounds.y0 < text_bounds.y1 <= bounds.y1 - 3
            assert cell.get_text().get_fontsize() >= 10
        assert figure.bbox.height > 829
        scrollbar_factory.assert_called_once()
        assert scrollbar_factory.call_args.kwargs["command"] == widget.yview
        assert widget.configure.call_args.kwargs["scrollregion"][3] > 829
        bindings["<MouseWheel>"](SimpleNamespace(delta=-120))
        widget.yview_scroll.assert_called_once_with(1, "units")
        preview = tmp_path / "forecast_table_resized.png"
        figure.savefig(preview, dpi=100)
        assert plt.imread(preview).shape[0] > 829
    finally:
        for figure, _axis in figures:
            plt.close(figure)


def test_forecast_table_scrolls_with_a_real_hidden_tk_canvas(monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display is unavailable: {error}")
    root.withdraw()

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    figures = []
    try:
        models = _forecast_summary_models(2, tuple(range(1, 31)))
        figures = runtime_plotting.plot_prediction_horizon_comparison(
            models, show=False
        )
        figure, axis = figures[-1]
        canvas = FigureCanvasTkAgg(figure, master=root)
        widget = canvas.get_tk_widget()
        widget.pack(fill="both", expand=True)
        monkeypatch.setattr(plt, "show", lambda: None)

        runtime_plotting._show_comparison_figure(figure)
        root.geometry("1886x829")
        root.update_idletasks()
        widget.event_generate("<Configure>", width=1886, height=829)
        root.update_idletasks()
        canvas.draw()

        assert canvas._comparison_table_scrollbar.winfo_exists()
        assert figure.bbox.height > 829
        widget.yview_moveto(1)
        assert widget.yview()[0] > 0
        renderer = canvas.get_renderer()
        for cell in axis.tables[0].get_celld().values():
            bounds = cell.get_window_extent(renderer)
            text_bounds = cell.get_text().get_window_extent(renderer)
            assert bounds.y0 + 3 <= text_bounds.y0 < text_bounds.y1 <= bounds.y1 - 3
    finally:
        root.destroy()
        for figure, _axis in figures:
            plt.close(figure)


@pytest.mark.parametrize("method,count", [("vi", 7), ("mcmc", 7), ("smc", 7)])
def test_scripts_keep_settings_in_headers_and_delegate_to_shared_workflows(
    tmp_path, monkeypatch, method, count
):
    module = _module()
    evaluation = runpy.run_path(
        ROOT / f"scripts/forecast_evaluation/evaluate_{method}_forcast_steps.py"
    )
    calls = []
    monkeypatch.setattr(
        module,
        "run_prediction_horizon_evaluation",
        lambda **kwargs: calls.append(kwargs),
    )
    assert evaluation["OUTPUT_DIR"] == ROOT / "results/forecast_evaluation"
    monkeypatch.setitem(evaluation["main"].__globals__, "OUTPUT_DIR", tmp_path)
    evaluation["main"]([])
    assert evaluation["PREDICTION_COUNTS"] == tuple(range(1, 101))
    assert calls[0]["prediction_counts"] == tuple(range(1, 101))
    assert calls[0]["compact"] is True
    assert calls[0]["output_dir"] == tmp_path
    assert calls[0]["experiment"].inference_method == method
    assert calls[0]["experiment"].observation_count == count
    assert not {"IMM_PYTHON", "METHODS", "BATCH_OBSERVATION_COUNTS"}.intersection(
        evaluation
    )
    assert "methods" not in calls[0] and "imm_python" not in calls[0]
    compare = runpy.run_path(ROOT / "scripts/model_comparison/compare_forcast_steps.py")
    assert compare["INPUT_DIR"] == ROOT / "results/forecast_evaluation"
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def test_cli_limits_observations_counts_windows_and_changes_the_output_directory(
    tmp_path, monkeypatch
):
    directory = tmp_path / "custom"
    _module_value, outputs, calls = _run(
        tmp_path,
        monkeypatch,
        methods=("vi",),
        argv=[
            "--observations",
            "9",
            "--prediction-counts",
            "1",
            "2",
            "--max-windows",
            "1",
            "--output-dir",
            str(directory),
            "--no-student-t-scores",
        ],
    )
    assert len(calls) == 1
    assert calls[0]["options"].inference_method == "vi"
    assert calls[0]["options"].observation_count == 9
    assert calls[0]["options"].max_windows == 1
    assert calls[0]["options"].student_t_scores is False
    assert len(outputs) == 2
    assert all(path.parent.parent == directory for path in outputs)
    assert all(path.name == "bayesian_ctrv_vi_09.csv" for path in outputs)
    assert pd.read_csv(outputs[-1])["prediction_count"].tolist() == [2, 2]
    assert not (tmp_path / "results").exists()


def test_export_failure_stops_without_creating_metadata(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr(
        module.evaluation, "export_evaluation_csv", lambda *args, **kwargs: False
    )
    with pytest.raises(OSError, match="Could not export forecast CSV"):
        _run(tmp_path, monkeypatch, methods=("vi",))
    assert not (tmp_path / "results" / module.FORECAST_METADATA_FILENAME).exists()


def test_partial_reruns_cannot_mix_old_and_new_forecast_generations(
    tmp_path, monkeypatch
):
    module, _outputs, _calls = _run(tmp_path, monkeypatch)
    config = {**module.inference.create_default_vi_config(), "algorithm": "fullrank"}
    _run(
        tmp_path,
        monkeypatch,
        methods=("vi",),
        prediction_counts=(2, 3),
        vi_config=config,
    )

    with pytest.raises(ValueError, match="generation"):
        module.read_prediction_horizon_evaluations(tmp_path / "results")

    # Regenerating all horizons for the method restores one consistent prefix set.
    _run(tmp_path, monkeypatch, methods=("vi",), vi_config=config)
    assert len(module.read_prediction_horizon_evaluations(tmp_path / "results")) == 2


def test_smc_forecast_steps_reuse_one_online_evaluation(tmp_path, monkeypatch):
    module, outputs, calls = _run(tmp_path, monkeypatch, methods=("smc",))
    assert len(calls) == 1
    assert calls[0]["options"].inference_method == "smc"
    assert calls[0]["options"].prediction_count == 3
    assert len(outputs) == 3
    assert all(path.name == "bayesian_ctrv_smc.csv" for path in outputs)
    table = module.read_prediction_horizon_evaluations(tmp_path / "results")[
        "Bayesian CTRV (SMC)"
    ]
    assert table["prediction_count"].tolist() == [1, 2, 3]
    assert table["window_count"].tolist() == [2, 2, 2]


def _run_imm(tmp_path, monkeypatch, **overrides):
    module = _module()
    calls = []
    predictions = _predictions("vi").drop(columns="configured_observation_count")
    predictions["inference_method"], predictions["model_variant"] = "imm", "imm"
    predictions["inference_mode"] = "online"
    predictions["converged"], predictions["mcmc_diagnostics_ok"] = None, None
    predictions["cov_xx"], predictions["cov_xy"], predictions["cov_yy"] = 2.0, 0.25, 3.0
    predictions["mode_cv"], predictions["mode_ctrv"], predictions["mode_ca"] = (
        1.0,
        0.0,
        0.0,
    )

    def evaluate(**kwargs):
        calls.append(kwargs)
        return predictions.copy(deep=True), None

    monkeypatch.setattr(module.imm_workflow, "run_imm_evaluation", evaluate)
    arguments = dict(
        data_file=tmp_path / "trajectory.csv",
        imm_python=tmp_path / "backend.py",
        output_dir=tmp_path / "results",
        prediction_counts=(1, 2, 3),
        max_windows=None,
        forecast_seed=42,
        argv=[],
    )
    arguments.update(overrides)
    outputs = module.run_imm_prediction_horizon_evaluation(**arguments)
    return module, outputs, calls


def test_imm_horizon_evaluation_forwards_measurement_noise(tmp_path, monkeypatch):
    _, _, calls = _run_imm(
        tmp_path, monkeypatch, argv=["--measurement-noise-std-m", "0.7"]
    )
    assert calls[0]["options"].measurement_noise_std_m == 0.7


def test_imm_script_keeps_header_settings_and_delegates_to_shared_workflow(
    tmp_path, monkeypatch
):
    module = _module()
    script = runpy.run_path(
        ROOT / "scripts/forecast_evaluation/evaluate_imm_forcast_steps.py"
    )
    calls = []
    monkeypatch.setattr(
        module,
        "run_imm_prediction_horizon_evaluation",
        lambda **kwargs: calls.append(kwargs),
    )
    assert script["OUTPUT_DIR"] == ROOT / "results/forecast_evaluation"
    monkeypatch.setitem(script["main"].__globals__, "OUTPUT_DIR", tmp_path)
    script["main"]([])
    assert script["PREDICTION_COUNTS"] == tuple(range(1, 101))
    assert calls[0]["compact"] is True
    assert calls[0]["output_dir"] == tmp_path
    assert calls[0]["imm_python"] == ROOT / "external/IMM/br24_imm.py"
    assert calls[0]["forecast_seed"] == 42
    assert "experiment" not in calls[0] and "priors" not in calls[0]
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def test_imm_exports_prefixes_once_and_preserves_covariances_and_modes(
    tmp_path, monkeypatch
):
    module, outputs, calls = _run_imm(tmp_path, monkeypatch)
    assert len(calls) == 1
    assert calls[0]["options"].prediction_count == 3
    assert calls[0]["options"].observation_count == 2
    assert calls[0]["options"].show_plot is False
    assert calls[0]["forecast_seed"] == 42
    assert len(outputs) == 3
    for count, path in enumerate(outputs, start=1):
        assert path.name == "imm.csv"
        table = pd.read_csv(path)
        assert len(table) == 2 * count
        assert table["prediction_count"].eq(count).all()
        assert table["cov_xy"].eq(0.25).all()
        assert table["mode_cv"].eq(1).all()
        assert "time" not in table
        assert "gaussian_energy_score_m" in table
    assert len(module.read_prediction_horizon_evaluations(tmp_path / "results")) == 1


def test_all_four_automated_models_share_forecast_step_comparison(
    tmp_path, monkeypatch
):
    module, _outputs, _calls = _run(
        tmp_path, monkeypatch, methods=("vi", "mcmc", "smc")
    )
    _run_imm(tmp_path, monkeypatch)
    models = module.read_prediction_horizon_evaluations(tmp_path / "results")
    assert list(models) == [
        "IMM",
        "Bayesian CTRV (SMC)",
        "Bayesian CTRV (VI, T=4)",
        "Bayesian CTRV (MCMC, T=7)",
    ]
    assert all(table["window_count"].eq(2).all() for table in models.values())
    assert all(
        table["runtime_prediction_count"].eq(3).all() for table in models.values()
    )


def test_real_smc_step_exports_work_without_an_imm_backend(tmp_path, monkeypatch):
    module = _module()
    data_file = tmp_path / "trajectory.csv"
    pd.DataFrame(
        {
            "time": np.arange(8, dtype=float),
            "x": np.arange(8, dtype=float),
            "y": np.zeros(8),
        }
    ).to_csv(data_file, index=False)
    monkeypatch.setattr(
        module.imm_workflow,
        "_load_optional_imm_tracker",
        lambda path: pytest.fail("SMC must not load the optional IMM backend"),
    )
    outputs = module.run_prediction_horizon_evaluation(
        data_file=data_file,
        output_dir=tmp_path / "results",
        prediction_counts=(1, 2, 3),
        experiment=_experiment(),
        priors=BayesianCTRVPriors(),
        max_windows=2,
        argv=["--no-student-t-scores"],
    )
    assert len(outputs) == 3
    table = module.read_prediction_horizon_evaluations(tmp_path / "results")[
        "Bayesian CTRV (SMC)"
    ]
    assert table["window_count"].tolist() == [2, 2, 2]
    assert table["forecast_count"].tolist() == [2, 4, 6]
    assert (
        np.isfinite(
            table[
                [
                    "ade_m",
                    "fde_m",
                    "rmse_m",
                    "mean_energy_score_m",
                    "mean_negative_log_predictive_density",
                ]
            ]
        )
        .all()
        .all()
    )
