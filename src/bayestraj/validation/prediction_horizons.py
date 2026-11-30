"""Stream horizon metrics or compare legacy forecasts on shared origin cohorts."""

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import re
import time
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bayestraj.inference.configuration as inference
import bayestraj.numeric_validation as numeric_validation
import bayestraj.validation.bayesian_ctrv_evaluation as evaluation
import bayestraj.validation.bayesian_ctrv_workflow as bayesian_workflow
import bayestraj.validation.cli as cli
import bayestraj.validation.comparison as comparison
import bayestraj.validation.imm_workflow as imm_workflow
import bayestraj.validation.metrics as metrics
import bayestraj.validation.rolling as rolling
import bayestraj.validation.runtime_plotting as runtime_plotting

METHOD_LABELS = {
    "imm": "IMM",
    "smc": "Bayesian CTRV (SMC)",
    "vi": "Bayesian CTRV (VI)",
    "mcmc": "Bayesian CTRV (MCMC)",
}
FORECAST_METADATA_FILENAME = "metadata.json"
LEGACY_FORECAST_METADATA_FILENAME = "forecast_steps_metadata.json"
FORECAST_SUMMARY_FILENAME = "forecast_steps_summary.csv"
METADATA_REPLACE_ATTEMPTS = 8
COMPACT_FORMAT = "forecast_metrics_v1"
COMPACT_METRIC_COLUMNS = (
    "reference_source",
    "inference_method",
    "configured_observation_count",
    "observation_count",
    "window_index",
    "forecast_origin_seconds",
    "horizon_steps",
    "horizon_seconds",
    "point_estimate",
    "ade_m",
    "fde_m",
    "rmse_m",
    "energy_score_m",
    "negative_log_predictive_density",
    "student_t_negative_log_predictive_density",
    "student_t_energy_score_m",
    "joint_coverage_50",
    "joint_coverage_90",
    "fit_runtime_seconds",
    "runtime_prediction_count",
    "converged",
    "mcmc_diagnostics_ok",
    "mcmc_rhat_max",
    "mcmc_divergences",
)
POSITION_UNCERTAINTY_COLUMNS = (
    "position_cov_xx_m2",
    "position_cov_xy_m2",
    "position_cov_yy_m2",
    "position_sigma_m",
    "uncertainty_source",
)


def _forecast_metric_rows(
    predictions: pd.DataFrame,
    counts: tuple[int, ...],
    *,
    export_uncertainty: bool = False,
) -> pd.DataFrame:
    """Reduce prefix metrics; optional covariance describes each endpoint only."""
    method = predictions["inference_method"].iloc[0]
    table = _validated_predictions(predictions, method).sort_values("horizon_step")
    columns = COMPACT_METRIC_COLUMNS + (
        POSITION_UNCERTAINTY_COLUMNS if export_uncertainty else ()
    )
    maximum = max(counts)
    if len(table) < maximum:
        return pd.DataFrame(columns=columns)
    if (
        table["window_index"].nunique() != 1
        or len(table) != maximum
        or not np.array_equal(table["horizon_step"], np.arange(1, maximum + 1))
    ):
        raise ValueError("Expected one complete maximum-horizon forecast.")
    first = table.iloc[0]
    rows = pd.DataFrame(index=np.arange(len(counts)), columns=columns)
    for field in (
        "reference_source",
        "inference_method",
        "observation_count",
        "window_index",
        "forecast_origin_seconds",
        "point_estimate",
        "fit_runtime_seconds",
        "converged",
        "mcmc_diagnostics_ok",
        "mcmc_rhat_max",
        "mcmc_divergences",
    ):
        rows[field] = first.get(field, np.nan)
    rows["configured_observation_count"] = (
        first.get("configured_observation_count", np.nan)
        if method in {"vi", "mcmc"}
        else np.nan
    )
    horizons = np.asarray(counts)
    indices = horizons - 1
    errors = table["position_error_m"].to_numpy(dtype=float)
    rows["horizon_steps"] = horizons
    rows["horizon_seconds"] = table["horizon_seconds"].to_numpy()[indices]
    rows["runtime_prediction_count"] = maximum
    rows["ade_m"] = np.cumsum(errors)[indices] / horizons
    rows["fde_m"] = errors[indices]
    rows["rmse_m"] = np.sqrt(np.cumsum(errors**2)[indices] / horizons)
    if export_uncertainty:
        covariance_fields = ("cov_xx", "cov_xy", "cov_yy")
        if not set(covariance_fields).issubset(table.columns):
            raise ValueError(
                "Uncertainty export requires predictive position covariance."
            )
        covariance = table[list(covariance_fields)].to_numpy(dtype=float)[indices]
        if not np.isfinite(covariance).all() or np.any(covariance[:, [0, 2]] < 0):
            raise ValueError(
                "Predictive position covariance must have finite variances."
            )
        rows[list(POSITION_UNCERTAINTY_COLUMNS[:3])] = covariance
        rows["position_sigma_m"] = np.sqrt(covariance[:, 0] + covariance[:, 2])
        rows["uncertainty_source"] = (
            "imm_analytic_mixture"
            if method == "imm"
            else "posterior_predictive_samples"
        )
    for destination, source in (
        ("energy_score_m", "energy_score_m"),
        ("negative_log_predictive_density", "negative_log_predictive_density"),
        (
            "student_t_negative_log_predictive_density",
            "student_t_negative_log_predictive_density",
        ),
        ("student_t_energy_score_m", "student_t_energy_score_m"),
        ("joint_coverage_50", "joint_covered_50"),
        ("joint_coverage_90", "joint_covered_90"),
    ):
        if source in table:
            rows[destination] = (
                np.cumsum(table[source].to_numpy(dtype=float))[indices] / horizons
            )
    return rows


def _run_compact_evaluation(
    workflow,
    options,
    *,
    method,
    directory,
    counts,
    observation_count,
    context,
    export_uncertainty: bool = False,
):
    """Flush one CSV batch after each fit; retain completed batches on interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / _filename(method, observation_count)
    data_file = Path(context["data_file"])
    record = {
        **context,
        "format": COMPACT_FORMAT,
        "export_uncertainty": export_uncertainty,
        "inference_method": method,
        "observation_count": observation_count,
        "prediction_counts": list(counts),
        "runtime_prediction_count": max(counts),
        "forecast_run_id": uuid.uuid4().hex,
        "point_estimate": "mean",
        "student_t_degrees_of_freedom": metrics.STUDENT_T_DEGREES_OF_FREEDOM,
        "data_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest()
        if data_file.is_file()
        else None,
        "status": "running",
        "completed_forecast_count": 0,
        "sha256": None,
    }
    columns = COMPACT_METRIC_COLUMNS + (
        POSITION_UNCERTAINTY_COLUMNS if export_uncertainty else ()
    )
    with destination.open("w", encoding="utf-8", newline="") as stream:
        stream.write(pd.DataFrame(columns=columns).to_csv(index=False))
        stream.flush()
        _store_compact_record(directory, destination.name, record)

        def save_forecast(table):
            rows = _forecast_metric_rows(
                table, counts, export_uncertainty=export_uncertainty
            )
            if rows.empty:
                return
            stream.write(rows.to_csv(index=False, header=False))
            stream.flush()
            record["completed_forecast_count"] += 1
            _store_compact_record(directory, destination.name, record)

        try:
            workflow(
                **options,
                on_forecast=save_forecast,
                retain_predictions=False,
                complete_forecasts_only=True,
            )
            if not record["completed_forecast_count"]:
                raise ValueError(
                    "No complete forecasts remain for the maximum prediction count."
                )
        except BaseException:
            record["status"] = "interrupted"
            try:
                _store_compact_record(directory, destination.name, record)
            except OSError as metadata_error:
                logging.getLogger(__name__).warning(
                    "Could not record interrupted evaluation metadata for %s: %s. "
                    "CSV rows already written remain available.",
                    destination,
                    metadata_error,
                )
            raise
    record["status"] = "complete"
    record["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    _store_compact_record(directory, destination.name, record)
    print(
        f"Saved {record['completed_forecast_count']} forecasts × {len(counts)} horizons: {destination}"
    )
    return (destination,)


def _positive_integer(name, value):
    number = numeric_validation.validate_non_negative_integer(name, value)
    if number == 0:
        raise ValueError(f"{name} must contain positive integers.")
    return number


def _prediction_counts(values):
    counts = tuple(_positive_integer("prediction_counts", value) for value in values)
    if not counts or len(set(counts)) != len(counts):
        raise ValueError("prediction_counts must contain distinct positive integers.")
    return tuple(sorted(counts))


def _filename(method, observation_count):
    if method == "imm":
        return "imm.csv"
    suffix = f"_{observation_count:02d}" if method in {"vi", "mcmc"} else ""
    return f"bayesian_ctrv_{method}{suffix}.csv"


def _validated_predictions(table, method):
    variant = "imm" if method == "imm" else "bayesian"
    table = comparison._validate_table(table, variant)
    if not table["inference_method"].eq(method).all():
        raise ValueError(f"Expected inference_method={method!r}.")
    comparison._validate_observation_count_scores(table, method)
    return table


def _require_common_cohort(tables):
    """Match all origins and each available prefix against the longest horizon."""
    reference_name = max(
        tables, key=lambda name: tables[name]["prediction_count"].max()
    )
    reference = tables[reference_name]
    origins = reference["forecast_origin_seconds"].unique()
    for name, table in tables.items():
        if not np.array_equal(origins, table["forecast_origin_seconds"].unique()):
            raise ValueError("Prediction horizons require identical forecast origins.")
        if name != reference_name:
            count = int(table["prediction_count"].max())
            comparison._align_forecasts(
                {
                    reference_name: reference[reference["horizon_step"] <= count],
                    name: table,
                }
            )


def _read_metadata(directory):
    path = directory / FORECAST_METADATA_FILENAME
    if not path.exists():
        path = directory / LEGACY_FORECAST_METADATA_FILENAME
        if not path.exists():
            return {}
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(content, dict)
            or content.get("version") != 1
            or not isinstance(content.get("evaluations"), dict)
            or not all(
                isinstance(record, dict) for record in content["evaluations"].values()
            )
        ):
            raise ValueError("Expected forecast-step evaluation records.")
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid forecast-step metadata: {path}") from error
    return content["evaluations"]


def _write_metadata(directory, records):
    """Replace JSON atomically, tolerating brief filesystem access denials."""
    path = directory / FORECAST_METADATA_FILENAME
    with TemporaryDirectory(prefix=".bayestraj-horizons-", dir=directory) as work:
        temporary = Path(work) / "metadata.json"
        temporary.write_text(
            json.dumps({"version": 1, "evaluations": records}, indent=2) + "\n",
            encoding="utf-8",
        )
        for attempt in range(METADATA_REPLACE_ATTEMPTS):
            try:
                temporary.replace(path)
                return
            except PermissionError as error:
                if attempt + 1 == METADATA_REPLACE_ATTEMPTS:
                    raise PermissionError(
                        f"Could not update forecast metadata {path}: access denied "
                        f"after {METADATA_REPLACE_ATTEMPTS} attempts. Close programs "
                        "using this file and check write permissions."
                    ) from error
                time.sleep(min(0.05 * 2**attempt, 0.5))


@contextmanager
def _windows_metadata_mutex(name):
    """Coordinate writers through a named kernel mutex without a lock file."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.ReleaseMutex.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    mutex = kernel.CreateMutexW(None, False, name)
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = kernel.WaitForSingleObject(mutex, 10_000)
        if result == 0x102:
            raise TimeoutError("Timed out waiting to update forecast metadata.")
        if result not in (
            0,
            0x80,
        ):  # A previous writer may have exited while owning it.
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            if not kernel.ReleaseMutex(mutex):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(mutex)


@contextmanager
def _metadata_guard(directory):
    """Serialize updates using OS objects, with no extra file in the output folder."""
    if os.name == "nt":
        location = os.path.normcase(str(Path(directory).resolve()))
        identifier = hashlib.sha256(location.encode("utf-8")).hexdigest()
        with _windows_metadata_mutex(
            f"Local\\bayestraj.forecast-metadata.{identifier}"
        ):
            yield
    else:
        import fcntl

        descriptor = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)


def _store_compact_record(directory, filename, record):
    """Merge only this run's record while other method processes are exporting."""
    with _metadata_guard(directory):
        records = _read_metadata(directory)
        records[filename] = record.copy()
        _write_metadata(directory, records)


def run_prediction_horizon_evaluation(
    *,
    data_file,
    output_dir,
    prediction_counts,
    experiment,
    priors,
    max_windows=None,
    credible_interval=0.9,
    vi_config=None,
    mcmc_config=None,
    fullrank_grad_samples=inference.DEFAULT_FULLRANK_GRAD_SAMPLES,
    compact=False,
    export_uncertainty: bool = False,
    argv=None,
):
    """Run one Bayesian CTRV configuration and export shorter forecast prefixes.

    Exclude shortened tail windows from every horizon. Forecast CSVs retain
    their existing model-specific schema. Runtime refers to the maximum-horizon
    evaluation, since shorter prefixes reuse its forecasts. Comparison scripts
    compute aggregate metrics and plots later without rerunning inference.
    compact=True instead streams one metric CSV with all horizons after each fit.
    With compact=True, export_uncertainty=True additionally exports latent
    predictive covariance and sqrt(trace(covariance)) at each endpoint, rather
    than a prefix average. Legacy per-position CSVs retain their existing schema.
    """
    if export_uncertainty and not compact:
        raise ValueError("Position uncertainty export requires compact=True.")
    parser = argparse.ArgumentParser(
        description=run_prediction_horizon_evaluation.__doc__
    )
    parser.add_argument(
        "--prediction-counts", type=int, nargs="+", default=prediction_counts
    )
    parser.add_argument(
        "--observations", type=int, default=experiment.observation_count
    )
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir))
    parser.add_argument("--max-windows", type=int, default=max_windows)
    cli.add_student_t_scores_argument(parser)
    arguments = parser.parse_args(argv)
    counts = _prediction_counts(arguments.prediction_counts)
    maximum = max(counts)
    method = experiment.inference_method
    if method not in inference.CTRV_ROLLING_INFERENCE_METHODS:
        raise ValueError("Prediction-horizon automation supports SMC, VI and MCMC.")
    observation_count = _positive_integer("observation_count", arguments.observations)
    if method in {"vi", "mcmc"} and observation_count < 2:
        raise ValueError("Batch observation_count must be at least two.")
    if arguments.max_windows is not None:
        _positive_integer("max_windows", arguments.max_windows)
    stride = (
        1
        if experiment.stride is None
        else _positive_integer("stride", experiment.stride)
    )
    if stride > maximum:
        raise ValueError("stride must not exceed the maximum prediction count.")
    if not 0 < credible_interval < 1:
        raise ValueError("credible_interval must lie between zero and one.")
    vi_config = inference.create_default_vi_config() if vi_config is None else vi_config
    directory = arguments.output_dir
    records = _read_metadata(directory)
    print(f"\n=== {method.upper()}: forecast {maximum} future positions ===")
    current = dataclasses.replace(
        experiment,
        observation_count=observation_count,
        prediction_count=maximum,
        stride=stride,
    )
    options = cli.BayesianCTRVEvaluationOptions(
        observation_count=observation_count,
        prediction_count=maximum,
        stride=stride,
        inference_method=method,
        vi_algorithm=vi_config["algorithm"],
        turn_rate_prior_abs_rate_deg_s=priors.turn_rate_prior_abs_rate_deg_s,
        inference_seed=experiment.inference_seed,
        position_noise_std_m=experiment.position_noise_std_m,
        position_noise_seed=experiment.position_noise_seed,
        require_converged=vi_config["require_converged"],
        max_windows=arguments.max_windows,
        student_t_scores=arguments.student_t_scores,
    )
    workflow_options = dict(
        data_file=data_file,
        experiment=current,
        priors=priors,
        vi_config=vi_config,
        mcmc_config=mcmc_config,
        fullrank_grad_samples=fullrank_grad_samples,
        credible_interval=credible_interval,
        options=options,
    )
    if export_uncertainty:
        workflow_options["include_position_covariance"] = True
    context = {
        "data_file": str(Path(data_file).resolve()),
        "inference_seed": experiment.inference_seed,
        "position_noise_std_m": experiment.position_noise_std_m,
        "position_noise_seed": experiment.position_noise_seed,
        "credible_interval": credible_interval,
        "stride": stride,
        "priors": dataclasses.asdict(priors),
    }
    if compact:
        return _run_compact_evaluation(
            bayesian_workflow.run_bayesian_ctrv_evaluation,
            workflow_options,
            method=method,
            directory=directory,
            counts=counts,
            observation_count=observation_count,
            export_uncertainty=export_uncertainty,
            context={
                **context,
                "vi_config": vi_config,
                "mcmc_config": inference.create_default_mcmc_config()
                if mcmc_config is None
                else mcmc_config,
                "smc_config": dataclasses.asdict(
                    inference.create_default_ctrv_smc_config()
                ),
                "student_t_scores": options.student_t_scores,
            },
        )
    predictions, _summary = bayesian_workflow.run_bayesian_ctrv_evaluation(
        **workflow_options
    )
    return _export_forecast_steps(
        predictions,
        method=method,
        directory=directory,
        counts=counts,
        observation_count=observation_count,
        records=records,
        context=context,
    )


def run_imm_prediction_horizon_evaluation(
    *,
    data_file,
    imm_python,
    output_dir,
    prediction_counts,
    max_windows=None,
    forecast_seed=42,
    credible_interval=0.9,
    stride=1,
    compact=False,
    export_uncertainty: bool = False,
    argv=None,
):
    """Export IMM prefixes, optionally including analytic endpoint covariance.

    export_uncertainty=True requires compact=True. The default legacy output
    already retains its existing analytic cov_xx, cov_xy and cov_yy columns.
    """
    if export_uncertainty and not compact:
        raise ValueError("Position uncertainty export requires compact=True.")
    parser = argparse.ArgumentParser(
        description=run_imm_prediction_horizon_evaluation.__doc__
    )
    parser.add_argument(
        "--prediction-counts", type=int, nargs="+", default=prediction_counts
    )
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir))
    parser.add_argument("--max-windows", type=int, default=max_windows)
    parser.add_argument("--seed", type=int, default=forecast_seed)
    parser.add_argument("--stride", type=int, default=stride)
    parser.add_argument("--measurement-noise-std-m", type=float, default=0.0)
    cli.add_student_t_scores_argument(parser)
    arguments = parser.parse_args(argv)
    counts = _prediction_counts(arguments.prediction_counts)
    if arguments.max_windows is not None:
        _positive_integer("max_windows", arguments.max_windows)
    stride = _positive_integer("stride", arguments.stride)
    if stride > max(counts):
        raise ValueError("stride must not exceed the maximum prediction count.")
    forecast_seed = numeric_validation.validate_non_negative_integer(
        "forecast_seed", arguments.seed
    )
    measurement_noise_std_m = numeric_validation.validate_non_negative_finite(
        "measurement_noise_std_m",
        arguments.measurement_noise_std_m,
    )
    if not 0 < credible_interval < 1:
        raise ValueError("credible_interval must lie between zero and one.")
    directory = arguments.output_dir
    records = _read_metadata(directory)
    options = cli.IMMEvaluationOptions(
        observation_count=2,
        prediction_count=max(counts),
        stride=stride,
        max_windows=arguments.max_windows,
        show_plot=False,
        student_t_scores=arguments.student_t_scores,
        measurement_noise_std_m=measurement_noise_std_m,
    )
    workflow_options = dict(
        data_file=data_file,
        imm_python=imm_python,
        options=options,
        credible_interval=credible_interval,
        forecast_seed=forecast_seed,
    )
    context = {
        "data_file": str(Path(data_file).resolve()),
        "inference_seed": forecast_seed,
        "measurement_noise_std_m": measurement_noise_std_m,
        "position_noise_std_m": 0.0,
        "position_noise_seed": None,
        "credible_interval": credible_interval,
        "stride": stride,
        "priors": None,
    }
    if compact:
        return _run_compact_evaluation(
            imm_workflow.run_imm_evaluation,
            workflow_options,
            method="imm",
            directory=directory,
            counts=counts,
            observation_count=options.observation_count,
            export_uncertainty=export_uncertainty,
            context={**context, "student_t_scores": options.student_t_scores},
        )
    predictions, _summary = imm_workflow.run_imm_evaluation(**workflow_options)
    return _export_forecast_steps(
        predictions,
        method="imm",
        directory=directory,
        counts=counts,
        observation_count=options.observation_count,
        records=records,
        context=context,
    )


def _export_forecast_steps(
    predictions, *, method, directory, counts, observation_count, records, context
):
    """Keep model-specific CSV fields while sharing prefix and cohort semantics."""
    maximum = max(counts)
    table = _validated_predictions(predictions, method)
    if table["prediction_count"].max() > maximum:
        raise ValueError("Forecasts exceed the configured maximum prediction count.")
    table = table.loc[table["prediction_count"] == maximum].copy()
    if table.empty:
        raise ValueError(
            "No complete forecasts remain for the maximum prediction count."
        )
    forecast_run_id = uuid.uuid4().hex
    outputs = []
    for count in counts:
        prefix = table.loc[table["horizon_step"] <= count].copy()
        prefix["prediction_count"] = count
        relative = Path(f"forecast_step_{count:02d}") / _filename(
            method, observation_count
        )
        destination = directory / relative
        if method == "imm":
            imm_workflow.export_evaluation_csv(prefix, destination)
        elif not evaluation.export_evaluation_csv(prefix, destination):
            raise OSError(f"Could not export forecast CSV: {destination}")
        records[relative.as_posix()] = {
            **context,
            "inference_method": method,
            "observation_count": observation_count,
            "prediction_count": count,
            "runtime_prediction_count": maximum,
            "forecast_run_id": forecast_run_id,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
        _write_metadata(directory, records)
        outputs.append(destination)
    return tuple(outputs)


def _forecast_step_files(directory):
    """Discover CSVs only in the numbered forecast-step directories."""
    if not directory.is_dir():
        raise ValueError(f"Forecast-step directory not found: {directory}")
    folders = {}
    for folder in directory.iterdir():
        match = re.fullmatch(r"forecast_step_(\d+)", folder.name)
        if not folder.is_dir() or match is None:
            continue
        count = _positive_integer("forecast step", int(match[1]))
        if count in folders:
            raise ValueError(
                f"Duplicate forecast step directory for {count} positions."
            )
        folders[count] = folder
    for count, folder in sorted(folders.items()):
        for path in sorted(folder.iterdir(), key=lambda value: value.name.casefold()):
            if (
                path.is_file()
                and path.suffix.lower() == ".csv"
                and path.name.casefold() != "summary.csv"
                and not path.stem.casefold().endswith("_associations")
            ):
                yield count, path


def _align_common_origins(tables):
    """Restrict manual and automated runs to one shared forecast-origin cohort."""
    common = None
    for table in tables.values():
        origins = table["forecast_origin_seconds"].unique()
        common = origins if common is None else np.intersect1d(common, origins)
    if common.size == 0:
        raise ValueError("The forecast-step CSVs have no common forecast origins.")
    aligned = {
        name: table.loc[table["forecast_origin_seconds"].isin(common)].copy()
        for name, table in tables.items()
    }
    _require_common_cohort(aligned)
    omitted = {
        name: table["forecast_origin_seconds"].nunique() - len(common)
        for name, table in tables.items()
    }
    if any(omitted.values()):
        warnings.warn(
            f"Comparing {len(common)} common forecast origins; omitted unmatched origins: "
            + ", ".join(f"{name}={count}" for name, count in omitted.items() if count),
            UserWarning,
            stacklevel=2,
        )
    return aligned


def _read_compact_metrics(path, record):
    """Validate CSV batches and use optional metadata for provenance checks."""
    table = pd.read_csv(path, float_precision="round_trip")
    required = set(COMPACT_METRIC_COLUMNS) - {
        "reference_source",  # Older exports do not declare reference provenance.
        "student_t_negative_log_predictive_density",
        "student_t_energy_score_m",
        "converged",
        "mcmc_diagnostics_ok",
        "mcmc_rhat_max",
        "mcmc_divergences",
    }
    missing = required.difference(table.columns)
    if missing or table.empty:
        raise ValueError(f"Empty compact metrics or missing columns: {sorted(missing)}")
    methods = table.inference_method.drop_duplicates()
    if len(methods) != 1 or methods.iloc[0] not in METHOD_LABELS:
        raise ValueError("Unsupported or inconsistent inference_method.")
    method = methods.iloc[0]
    count = 0
    if method in {"vi", "mcmc"}:
        configured = pd.to_numeric(table.configured_observation_count, errors="raise")
        if (
            not np.isfinite(configured.to_numpy(dtype=float)).all()
            or configured.nunique() != 1
            or not configured.eq(np.floor(configured)).all()
            or (configured < 2).any()
        ):
            raise ValueError(
                "configured_observation_count must contain one integer >= 2."
            )
        count = int(configured.iloc[0])
    if path.name != _filename(method, count):
        raise ValueError(
            "CSV path disagrees with inference_method or configured_observation_count."
        )
    if table.point_estimate.nunique(dropna=False) != 1 or table.point_estimate.iloc[
        0
    ] not in {"mean", "median"}:
        raise ValueError(
            "point_estimate must contain one supported value: mean or median."
        )
    finite = (
        "window_index",
        "forecast_origin_seconds",
        "horizon_steps",
        "horizon_seconds",
        "ade_m",
        "fde_m",
        "rmse_m",
        "energy_score_m",
        "negative_log_predictive_density",
        "joint_coverage_50",
        "joint_coverage_90",
        "fit_runtime_seconds",
        "runtime_prediction_count",
    )
    for field in finite:
        table[field] = pd.to_numeric(table[field], errors="raise")
        if not np.isfinite(table[field].to_numpy(dtype=float)).all():
            raise ValueError(f"{field} must contain finite numbers.")
    for field in ("window_index", "horizon_steps", "runtime_prediction_count"):
        if not table[field].eq(np.floor(table[field])).all():
            raise ValueError(f"{field} must contain integers.")
        table[field] = table[field].astype(int)
    counts = _prediction_counts(table.horizon_steps.unique())
    if not table.runtime_prediction_count.eq(max(counts)).all():
        raise ValueError(
            "runtime_prediction_count must match the maximum horizon_steps."
        )
    if table.duplicated(["forecast_origin_seconds", "horizon_steps"]).any():
        raise ValueError("Duplicate forecast origins and horizons.")
    table = table.sort_values(["forecast_origin_seconds", "horizon_steps"]).reset_index(
        drop=True
    )
    grouped = table.groupby("forecast_origin_seconds", sort=False)
    if not grouped.size().eq(len(counts)).all():
        raise ValueError("Each forecast origin must contain every requested horizon.")
    if (
        not grouped.window_index.nunique().eq(1).all()
        or not table.groupby("window_index")
        .forecast_origin_seconds.nunique()
        .eq(1)
        .all()
        or not grouped.fit_runtime_seconds.nunique().eq(1).all()
    ):
        raise ValueError(
            "Forecast identifiers and runtime must be constant within each origin."
        )
    if (table.horizon_seconds <= 0).any() or (
        grouped.horizon_seconds.diff().dropna() <= 0
    ).any():
        raise ValueError("horizon_seconds must increase within each forecast origin.")
    for field in ("ade_m", "fde_m", "rmse_m", "energy_score_m", "fit_runtime_seconds"):
        if (table[field] < 0).any():
            raise ValueError(f"{field} must be nonnegative.")
    for field in ("joint_coverage_50", "joint_coverage_90"):
        if not table[field].between(0, 1).all():
            raise ValueError(f"{field} must lie between zero and one.")
    if (table.joint_coverage_50 > table.joint_coverage_90 + 1e-12).any():
        raise ValueError("joint_coverage_50 must not exceed joint_coverage_90.")
    for field in ("converged", "mcmc_diagnostics_ok"):
        if (
            field in table
            and not table[field]
            .dropna()
            .map(lambda value: isinstance(value, (bool, np.bool_)))
            .all()
        ):
            raise ValueError(f"{field} must contain boolean values.")
    if record is not None:
        if record.get("format") != COMPACT_FORMAT:
            raise ValueError("Unsupported compact metadata format.")
        if (
            record.get("status") == "complete"
            and record.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("Forecast CSV no longer matches its metadata.")
        if record["inference_method"] != method:
            raise ValueError("inference_method disagrees with metadata.")
        recorded_count = _positive_integer(
            "metadata observation_count", record["observation_count"]
        )
        if method in {"vi", "mcmc"} and recorded_count != count:
            raise ValueError("configured_observation_count disagrees with metadata.")
        if not table.point_estimate.eq(record.get("point_estimate")).all():
            raise ValueError("point_estimate disagrees with metadata.")
        if tuple(record["prediction_counts"]) != counts or record.get(
            "runtime_prediction_count"
        ) != max(counts):
            raise ValueError("Prediction counts disagree with metadata.")
    return table, method, count


def _summarize_compact_metrics(table, method):
    rows = []
    for count, group in table.groupby("horizon_steps", sort=True):
        runtime = group.fit_runtime_seconds
        row = dict(
            inference_method=method,
            inference_mode="batch" if method in {"vi", "mcmc"} else "online",
            prediction_count=int(count),
            window_count=len(group),
            forecast_count=int(count) * len(group),
            mean_horizon_seconds=float(group.horizon_seconds.mean()),
            min_horizon_seconds=float(group.horizon_seconds.min()),
            max_horizon_seconds=float(group.horizon_seconds.max()),
            ade_m=float(group.ade_m.mean()),
            fde_m=float(group.fde_m.mean()),
            rmse_m=float(np.sqrt(np.mean(group.rmse_m**2))),
            mean_energy_score_m=float(group.energy_score_m.mean()),
            mean_negative_log_predictive_density=float(
                group.negative_log_predictive_density.mean()
            ),
            total_negative_log_predictive_density=float(
                group.negative_log_predictive_density.sum() * count
            ),
            joint_coverage_50=float(group.joint_coverage_50.mean()),
            joint_coverage_90=float(group.joint_coverage_90.mean()),
            mean_fit_runtime_seconds=float(runtime.mean()),
            median_fit_runtime_seconds=float(runtime.median()),
            total_computation_time_seconds=float(runtime.sum()),
            runtime_prediction_count=int(group.runtime_prediction_count.iloc[0]),
        )
        for field in (
            "student_t_negative_log_predictive_density",
            "student_t_energy_score_m",
        ):
            if field in group:
                row[f"mean_{field}"] = float(group[field].mean())
        for field, destination in (
            ("converged", "vi_convergence_rate"),
            ("mcmc_diagnostics_ok", "mcmc_diagnostics_pass_rate"),
        ):
            row[destination] = (
                float(group[field].dropna().mean())
                if field in group and group[field].notna().any()
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _read_compact_evaluations(directory, paths, records):
    tables, configurations, ordering, active, methods = {}, {}, {}, {}, {}
    for path in paths:
        try:
            record = records.get(path.name)
            table, method, count = _read_compact_metrics(path, record)
            label = METHOD_LABELS[method]
            if method in {"vi", "mcmc"}:
                label = label[:-1] + f", T={count})"
            if label in tables:
                raise ValueError("Duplicate model configuration.")
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"{path.name}: {error}") from error
        tables[label], methods[label] = table, method
        if record is not None:
            active[label] = record
        configurations[label] = tuple(sorted(table.horizon_steps.unique()))
        ordering[label] = (tuple(METHOD_LABELS).index(method), count)
    if len(set(configurations.values())) != 1:
        raise ValueError("Each model must contain the same prediction counts.")
    if len({table.point_estimate.iloc[0] for table in tables.values()}) != 1:
        raise ValueError("Models require a matching point_estimate.")
    for field in (
        "data_file",
        "data_sha256",
        "position_noise_std_m",
        "credible_interval",
        "stride",
        "point_estimate",
        "runtime_prediction_count",
        "inference_seed",
        "position_noise_seed",
        "priors",
    ):
        relevant = [
            record
            for record in active.values()
            if field not in {"inference_seed", "position_noise_seed", "priors"}
            or record["inference_method"] != "imm"
        ]
        if (
            len({json.dumps(record.get(field), sort_keys=True) for record in relevant})
            > 1
        ):
            raise ValueError(
                f"Incompatible metadata {field} across prediction horizons."
            )
    common = None
    for table in tables.values():
        origins = table.forecast_origin_seconds.unique()
        common = origins if common is None else np.intersect1d(common, origins)
    if common.size == 0:
        raise ValueError("The forecast-step CSVs have no common forecast origins.")
    omitted = {
        label: table.forecast_origin_seconds.nunique() - len(common)
        for label, table in tables.items()
    }
    if any(omitted.values()):
        warnings.warn(
            f"Comparing {len(common)} common origins; omitted unmatched origins: {omitted}",
            UserWarning,
            stacklevel=2,
        )
    reference = None
    models = {}
    for label in sorted(tables, key=ordering.__getitem__):
        table = tables[label].loc[tables[label].forecast_origin_seconds.isin(common)]
        seconds = table.horizon_seconds.to_numpy()
        if reference is not None and not np.allclose(
            reference, seconds, atol=1e-6, rtol=0
        ):
            raise ValueError(
                "Models require matching horizon_seconds at shared origins."
            )
        reference = seconds
        models[label] = _summarize_compact_metrics(table, methods[label])
    return models


def read_prediction_horizon_evaluations(input_dir):
    """Compare compact metric CSVs, falling back to legacy forecast_step_* folders.

    Metadata is optional. Where available, it protects
    exported prefixes against modification and mixed generations. Every model
    must provide the same forecast steps; metrics use their shared origins.
    """
    directory = Path(input_dir)
    records = _read_metadata(directory)
    compact_paths = sorted(
        path
        for path in directory.glob("*.csv")
        if re.fullmatch(r"imm|bayesian_ctrv_(?:smc|vi_\d+|mcmc_\d+)", path.stem)
    )
    if compact_paths:
        return _read_compact_evaluations(directory, compact_paths, records)
    tables, tracked, grouped, configurations, ordering, generations = (
        {},
        {},
        {},
        {},
        {},
        {},
    )
    active_records = {}
    for count, path in _forecast_step_files(directory):
        relative = path.relative_to(directory).as_posix()
        record = records.get(relative)
        try:
            raw = pd.read_csv(path, float_precision="round_trip")
            if record is None and not {"model_variant", "inference_method"}.issubset(
                raw.columns
            ):
                continue
            maximum, forecast_run_id = np.nan, None
            if record is not None:
                method = record["inference_method"]
                if record["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError("Forecast CSV no longer matches its metadata.")
            else:
                methods = raw["inference_method"].drop_duplicates()
                if len(methods) != 1:
                    raise ValueError("Each CSV requires one inference_method.")
                method = methods.iloc[0]
            if method not in METHOD_LABELS:
                raise ValueError("Unsupported inference_method.")
            table = _validated_predictions(raw, method)
            if (table["prediction_count"] > count).any():
                raise ValueError(
                    "prediction_count exceeds the forecast step directory."
                )
            if record is not None:
                recorded_count = _positive_integer(
                    "metadata prediction_count", record["prediction_count"]
                )
                observation_count = _positive_integer(
                    "metadata observation_count", record["observation_count"]
                )
                maximum = _positive_integer(
                    "metadata runtime_prediction_count",
                    record["runtime_prediction_count"],
                )
                forecast_run_id = record["forecast_run_id"]
                if not isinstance(forecast_run_id, str) or not forecast_run_id:
                    raise ValueError("Invalid metadata forecast generation.")
                expected = (
                    f"forecast_step_{count:02d}/{_filename(method, observation_count)}"
                )
                if relative != expected or recorded_count != count or count > maximum:
                    raise ValueError(
                        "CSV path or prediction count disagrees with metadata."
                    )
                if not table["prediction_count"].eq(count).all():
                    raise ValueError("prediction_count disagrees with metadata.")
                if method in {"vi", "mcmc"} and (
                    "configured_observation_count" not in table
                    or not table["configured_observation_count"]
                    .eq(observation_count)
                    .all()
                ):
                    raise ValueError(
                        "configured_observation_count disagrees with metadata."
                    )
                tracked[relative] = table
                active_records[relative] = record
            # Ordinary manual evaluations include shortened tail windows.
            table = table.loc[table["prediction_count"] == count].copy()
            if table.empty:
                raise ValueError(
                    "No complete forecasts match this forecast step directory."
                )
            label = runtime_plotting.comparison_model_label(
                METHOD_LABELS[method], table
            )
            observation_count = (
                int(table["configured_observation_count"].iloc[0])
                if method in {"vi", "mcmc"}
                and "configured_observation_count" in table
                and table["configured_observation_count"].notna().any()
                else 0
            )
            if count in configurations.get(label, set()):
                raise ValueError(
                    "Duplicate model configuration for this forecast step."
                )
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"{relative}: {error}") from error
        tables[relative] = table
        configurations.setdefault(label, set()).add(count)
        grouped.setdefault(label, []).append((count, maximum, relative))
        ordering[label] = (tuple(METHOD_LABELS).index(method), observation_count)
        generations.setdefault(label, set()).add(forecast_run_id)
    if not tables:
        raise ValueError(
            f"No forecast CSVs found in forecast_step_* directories: {directory}"
        )
    fields = (
        "data_file",
        "inference_seed",
        "position_noise_std_m",
        "position_noise_seed",
        "credible_interval",
        "stride",
        "priors",
        "runtime_prediction_count",
    )
    for field in fields:
        relevant_records = [
            record
            for record in active_records.values()
            if field not in {"inference_seed", "position_noise_seed", "priors"}
            or record["inference_method"] != "imm"
        ]
        if (
            len(
                {
                    json.dumps(record.get(field), sort_keys=True)
                    for record in relevant_records
                }
            )
            > 1
        ):
            raise ValueError(
                f"Incompatible metadata {field} across prediction horizons."
            )
    if len({tuple(sorted(counts)) for counts in configurations.values()}) != 1:
        raise ValueError("Each model must contain the same prediction counts.")
    if any(None in run_ids and len(run_ids) > 1 for run_ids in generations.values()):
        raise ValueError("Missing metadata for some automated forecast prefixes.")
    if any(len(run_ids) != 1 for run_ids in generations.values()):
        raise ValueError(
            "Mixed forecast generations: regenerate all prediction counts for each model."
        )
    for entries in grouped.values():
        prefixes = {
            relative: tracked[relative]
            for _count, _maximum, relative in entries
            if relative in tracked
        }
        if prefixes:
            _require_common_cohort(prefixes)
    tables = _align_common_origins(tables)
    models = {}
    for label in sorted(grouped, key=ordering.__getitem__):
        entries = grouped[label]
        rows = []
        for count, maximum, relative in sorted(entries, key=lambda entry: entry[0]):
            table = tables[relative]
            summary = rolling.summarize_rolling_predictions(
                table,
                online_inference_methods=(*inference.ONLINE_INFERENCE_METHODS, "imm"),
            )
            row = {
                field.name: getattr(summary, field.name)
                for field in dataclasses.fields(summary)
                if field.name != "per_horizon_table"
            }
            row.update(
                prediction_count=count,
                runtime_prediction_count=maximum,
                mean_horizon_seconds=float(
                    table.loc[table["horizon_step"] == count, "horizon_seconds"].mean()
                ),
                rmse_m=float(np.sqrt(np.mean(table["position_error_m"] ** 2))),
            )
            rows.append(row)
        models[label] = pd.DataFrame(rows)
    return models


def run_prediction_horizon_comparison(
    input_dir,
    *,
    show=True,
    output_dir=None,
    show_points=True,
    show_summary_table=True,
    horizon_x_axis="steps",
    metric_y_scale="linear",
    plot_language="de",
):
    """Write forecast_steps_summary.csv and plot metrics without running models."""
    models = read_prediction_horizon_evaluations(input_dir)
    summary = pd.DataFrame(
        [
            {"model": label, **row}
            for label, table in models.items()
            for row in table.to_dict("records")
        ]
    )
    destination = Path(input_dir) / FORECAST_SUMMARY_FILENAME
    if not evaluation.export_evaluation_csv(summary, destination, summary=True):
        raise OSError(f"Could not export prediction-horizon summary: {destination}")
    print(
        summary[
            ["model", "prediction_count", *runtime_plotting.PREDICTION_HORIZON_METRICS]
        ].to_string(index=False)
    )
    print(
        "Automated prefixes retain the longest-forecast runtime; manual CSV runtimes remain as recorded."
    )
    figures = runtime_plotting.plot_prediction_horizon_comparison(
        models,
        show=show,
        output_dir=output_dir,
        show_points=show_points,
        show_summary_table=show_summary_table,
        horizon_x_axis=horizon_x_axis,
        metric_y_scale=metric_y_scale,
        plot_language=plot_language,
    )
    if not show:
        for figure, _axis in figures:
            plt.close(figure)
    return models
