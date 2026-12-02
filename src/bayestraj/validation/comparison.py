"""Compare saved Bayesian CTRV and IMM rolling evaluation results."""

import dataclasses
import hashlib
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bayestraj.inference.configuration as inference
import bayestraj.validation.bayesian_ctrv_evaluation as evaluation
import bayestraj.validation.metrics as metrics
import bayestraj.validation.rolling as rolling
import bayestraj.validation.runtime_plotting as runtime_plotting

MODEL_CSV_SPECS = {
    "IMM_CSV": ("imm", "imm", "IMM"),
    "BAYESIAN_SMC_CSV": ("bayesian", "smc", "Bayesian CTRV (SMC)"),
    "BAYESIAN_VI_CSV": ("bayesian", "vi", "Bayesian CTRV (VI)"),
    "BAYESIAN_MCMC_CSV": ("bayesian", "mcmc", "Bayesian CTRV (MCMC)"),
}

NUMERIC_COLUMNS = (
    "window_index",
    "forecast_origin_seconds",
    "horizon_step",
    "horizon_seconds",
    "prediction_count",
    "x_actual",
    "y_actual",
    "x_median",
    "y_median",
    "position_error_m",
    "energy_score_m",
    "negative_log_predictive_density",
    "fit_runtime_seconds",
)


def _point_estimate_name(predictions):
    """Read a legacy declaration; current forecast CSVs use the mean."""
    if "point_estimate" in predictions:
        values = predictions["point_estimate"]
        if (
            values.isna().any()
            or values.nunique() != 1
            or not values.isin(["mean", "median"]).all()
        ):
            raise ValueError("point_estimate must be one constant 'mean' or 'median'.")
        return values.iloc[0]
    return "mean"


def _validate_table(predictions, model_variant):
    """Require finite forecasts and errors matching the declared point estimate."""
    attributes = predictions.attrs.copy()
    predictions = predictions.copy()
    predictions.attrs = attributes
    for name, csv_name in metrics.GAUSSIAN_SCORE_CSV_NAMES.items():
        if csv_name not in predictions:
            continue
        if name in predictions:
            if not np.array_equal(
                pd.to_numeric(predictions[name]), pd.to_numeric(predictions[csv_name])
            ):
                raise ValueError(f"Conflicting {name} and {csv_name} columns.")
            predictions.drop(columns=name, inplace=True)
        predictions.rename(columns={csv_name: name}, inplace=True)
    if "log_predictive_density" in predictions:
        legacy = -pd.to_numeric(
            predictions.pop("log_predictive_density"), errors="raise"
        )
        if "negative_log_predictive_density" not in predictions:
            predictions["negative_log_predictive_density"] = legacy
        elif not np.allclose(
            pd.to_numeric(
                predictions["negative_log_predictive_density"], errors="raise"
            ),
            legacy,
        ):
            raise ValueError("Conflicting log predictive density and NLPD columns.")
    point_estimate = _point_estimate_name(predictions)
    numeric_columns = (
        (*NUMERIC_COLUMNS, "x_mean", "y_mean")
        if point_estimate == "mean"
        else NUMERIC_COLUMNS
    )
    required = {
        *numeric_columns,
        "inference_method",
        "joint_covered_50",
        "joint_covered_90",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Missing {model_variant} CSV columns: {missing}")
    if predictions.empty:
        raise ValueError(f"The {model_variant} evaluation table is empty.")
    evaluation.validate_legacy_score_columns(predictions)
    table = predictions.drop(
        columns=list(evaluation.LEGACY_SCORE_DEFINITIONS), errors="ignore"
    )
    table.attrs = attributes
    table = table.reset_index(drop=True)
    for name in numeric_columns:
        table[name] = pd.to_numeric(table[name], errors="raise")
    if not np.all(np.isfinite(table[list(numeric_columns)].to_numpy(dtype=float))):
        raise ValueError(f"The {model_variant} CSV must contain finite numeric values.")
    for column in ("joint_covered_50", "joint_covered_90"):
        if table[column].isna().any() or not table[column].isin([False, True]).all():
            raise ValueError(f"{column} must contain boolean coverage flags or 0/1.")
        table[column] = table[column].astype(bool)
    if (table["joint_covered_50"] & ~table["joint_covered_90"]).any():
        raise ValueError("Joint 50% coverage must be nested inside joint 90% coverage.")
    for name in ("window_index", "horizon_step", "prediction_count"):
        values = table[name].to_numpy(dtype=float)
        lower_bound = 0 if name == "window_index" else 1
        if np.any(values < lower_bound) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} must contain integers >= {lower_bound}.")
    if (table[["position_error_m", "fit_runtime_seconds"]] < 0).any().any():
        raise ValueError("Position errors and runtime must be non-negative.")
    methods = table["inference_method"]
    if (
        methods.isna().any()
        or methods.nunique() != 1
        or not isinstance(methods.iloc[0], str)
        or not methods.iloc[0].strip()
    ):
        raise ValueError("Each CSV must have exactly one inference_method.")
    if model_variant == "imm" and methods.iloc[0] != "imm":
        raise ValueError("The IMM CSV must have inference_method='imm'.")
    if model_variant == "bayesian" and methods.iloc[0] not in (
        inference.CTRV_ROLLING_INFERENCE_METHODS
    ):
        raise ValueError(f"Unsupported Bayesian inference_method={methods.iloc[0]!r}.")
    table["inference_mode"] = _inference_mode_for_method(methods.iloc[0])
    keys = ["forecast_origin_seconds", "horizon_step"]
    if table.duplicated(keys).any():
        raise ValueError("Duplicate forecast origin/horizon rows in an evaluation CSV.")
    if table.groupby("forecast_origin_seconds")["window_index"].nunique().max() != 1:
        raise ValueError("Each forecast origin must belong to exactly one window.")
    for _, window in table.groupby("window_index", sort=False):
        if window["forecast_origin_seconds"].nunique() != 1:
            raise ValueError("Each window must have exactly one forecast origin.")
        if window["fit_runtime_seconds"].nunique() != 1:
            raise ValueError("Each window must have one constant fit_runtime_seconds.")
        if (
            window["prediction_count"].nunique() != 1
            or len(window) != window["prediction_count"].iloc[0]
        ):
            raise ValueError(
                "Each window must contain its complete prediction_count horizons."
            )
        window = window.sort_values("horizon_step")
        if not np.array_equal(window["horizon_step"], np.arange(1, len(window) + 1)):
            raise ValueError(
                "Each window must have consecutive horizon steps starting at 1."
            )
        horizons = window["horizon_seconds"].to_numpy(dtype=float)
        if np.any(horizons <= 0) or np.any(np.diff(horizons) <= 0):
            raise ValueError("Forecast horizons must be positive and increasing.")
    expected_errors = np.hypot(
        table[f"x_{point_estimate}"] - table["x_actual"],
        table[f"y_{point_estimate}"] - table["y_actual"],
    )
    if not np.allclose(
        table["position_error_m"], expected_errors, rtol=1e-8, atol=1e-6
    ):
        raise ValueError(
            f"position_error_m must match the saved {point_estimate} positions and reference."
        )
    table = table.sort_values(keys).reset_index(drop=True)
    table.attrs = attributes
    return table


def prepare_comparison(bayesian, imm):
    """Align complete forecasts by physical time, never by CSV row/window number."""
    models = {
        "Bayesian CTRV": _validate_table(bayesian, "bayesian"),
        "IMM": _validate_table(imm, "imm"),
    }
    return tuple(_align_forecasts(models).values())


def _align_forecasts(models):
    """Match origins and horizons, which also determine numeric target times."""
    if len(models) < 2:
        raise ValueError("Select at least two CSV files for comparison.")
    common = None
    for table in models.values():
        origins = table["forecast_origin_seconds"].unique()
        common = origins if common is None else np.intersect1d(common, origins)
    if common.size == 0:
        raise ValueError("The CSV files have no common forecast origin times.")
    aligned = {}
    for label, table in models.items():
        matched = table[table["forecast_origin_seconds"].isin(common)].reset_index(
            drop=True
        )
        matched.attrs = table.attrs.copy()
        aligned[label] = matched
    reference_label, left = next(iter(aligned.items()))
    keys = ["forecast_origin_seconds", "horizon_step"]
    for label, right in aligned.items():
        if label == reference_label:
            continue
        if left[keys].shape != right[keys].shape or not np.array_equal(
            left[keys], right[keys]
        ):
            raise ValueError(
                "Common forecast origins must have identical complete horizons "
                f"({reference_label}, {label})."
            )
        if not np.allclose(
            left["horizon_seconds"], right["horizon_seconds"], rtol=0, atol=1e-6
        ):
            raise ValueError(
                f"Common forecasts have different horizon_seconds ({reference_label}, {label})."
            )
        if not np.allclose(
            left[["x_actual", "y_actual"]],
            right[["x_actual", "y_actual"]],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"Common forecasts must use the same reference positions ({reference_label}, {label})."
            )
    omitted = {
        label: table["forecast_origin_seconds"].nunique() - len(common)
        for label, table in models.items()
    }
    if any(omitted.values()):
        warnings.warn(
            f"Comparing {len(common)} common origins; omitted unmatched origins: "
            + ", ".join(f"{label}={count}" for label, count in omitted.items())
            + ".",
            UserWarning,
            stacklevel=2,
        )
    return aligned


def _read_csv(path):
    if not path.is_file():
        raise ValueError(
            f"Evaluation CSV not found: {path}. Generate or supply a saved evaluation CSV; "
            "this comparison never starts either model."
        )
    return pd.read_csv(path, float_precision="round_trip")


def _model_variant_for_method(method: str) -> str:
    """Derive the model family from its required single inference method."""
    if method == "imm":
        return "imm"
    if method in inference.CTRV_ROLLING_INFERENCE_METHODS:
        return "bayesian"
    raise ValueError(f"Unsupported inference_method={method!r}.")


def _inference_mode_for_method(method: str) -> str:
    """Derive the internal batch/online mode from one inference method."""
    if method == "imm" or method in inference.ONLINE_INFERENCE_METHODS:
        return "online"
    if method in inference.BATCH_INFERENCE_METHODS:
        return "batch"
    raise ValueError(f"Unsupported inference_method={method!r}.")


def read_comparison_csvs(
    bayesian_csv: str | Path, imm_csv: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read and align complete saved forecasts without running either model."""
    return prepare_comparison(_read_csv(Path(bayesian_csv)), _read_csv(Path(imm_csv)))


def read_model_comparison_csvs(csv_paths):
    """Read and align named CSVs in online-then-batch display order."""
    unknown = set(csv_paths).difference(MODEL_CSV_SPECS)
    if unknown:
        raise ValueError(f"Unknown comparison CSV variables: {sorted(unknown)}")
    selected = {
        name: csv_paths[name]
        for name in MODEL_CSV_SPECS
        if csv_paths.get(name) is not None
    }
    if len(selected) < 2:
        raise ValueError("Select at least two CSV files for comparison.")
    models = {}
    for variable, path in selected.items():
        variant, method, label = MODEL_CSV_SPECS[variable]
        try:
            table = _validate_table(_read_csv(Path(path)), variant)
        except ValueError as error:
            raise ValueError(f"{variable}: {error}") from error
        if table["inference_method"].iloc[0] != method:
            raise ValueError(f"{variable} requires inference_method={method!r}: {path}")
        models[label] = table
    return _align_forecasts(models)


def read_model_comparison_directory(input_dir: str | Path):
    """Read every forecast CSV directly in a folder, retaining each saved run.

    Model metadata determines labels and online-then-batch ordering. Batch runs
    include their configured window size; repeated configurations also include
    their filenames. Summary, association and other non-forecast tables are
    skipped. Recognized forecasts must pass the usual validation and alignment.
    """
    directory = Path(input_dir).expanduser()
    if not directory.is_dir():
        raise ValueError(f"Evaluation CSV directory not found: {directory}")
    specs = {
        (variant, method): (index, label)
        for index, (variant, method, label) in enumerate(MODEL_CSV_SPECS.values())
    }
    entries = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        if path.name.casefold() == "summary.csv" or path.stem.casefold().endswith(
            "_associations"
        ):
            continue
        try:
            table = _read_csv(path)
            if "inference_method" not in table.columns:
                continue
            methods = table["inference_method"].drop_duplicates()
            if len(methods) != 1:
                raise ValueError("Each CSV must have exactly one inference_method.")
            variant = _model_variant_for_method(methods.iloc[0])
            table = _validate_table(table, variant)
            method = table["inference_method"].iloc[0]
            order, label = specs[variant, method]
            label = runtime_plotting.comparison_model_label(label, table)
            count = (
                int(table["configured_observation_count"].iloc[0])
                if method in {"vi", "mcmc"}
                and "configured_observation_count" in table
                and table["configured_observation_count"].notna().any()
                else 0
            )
        except (OSError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
        entries.append((order, count, path.name, label, table))
    if len(entries) < 2:
        raise ValueError(f"Select at least two forecast CSV files in {directory}.")
    label_counts = Counter(entry[3] for entry in entries)
    models = {}
    for _order, _count, filename, label, table in sorted(
        entries, key=lambda entry: (entry[0], entry[1], entry[2].casefold())
    ):
        if label_counts[label] > 1:
            label = f"{label} [{filename}]"
        models[label] = table
    return _align_forecasts(models)


def read_observation_count_evaluations(mcmc_dir=None, vi_dir=None):
    """Recompute summaries from saved forecasts, without reading old summaries.

    Require identical complete forecast cohorts across all selected files. Old
    folders without metadata remain usable; unavailable provenance stays empty.
    """
    if mcmc_dir is None and vi_dir is None:
        raise ValueError("Provide at least one observation-count results directory.")
    models, cohorts, provenance = {}, {}, []
    for method, directory in (("mcmc", mcmc_dir), ("vi", vi_dir)):
        if directory is None:
            continue
        directory = Path(directory)
        metadata = evaluation.read_observation_count_metadata(directory)
        rows, counts, seeds = [], set(), set()
        for path in sorted(directory.glob(f"bayesian_ctrv_{method}_*.csv")):
            match = re.fullmatch(rf"bayesian_ctrv_{method}_(\d+)\.csv", path.name)
            if match is None:
                continue
            count = int(match[1])
            if count < 2 or count in counts:
                raise ValueError(f"Duplicate or invalid observation count in {path}.")
            counts.add(count)
            record = metadata.get(path.name)
            if record is not None:
                _validate_observation_count_metadata(record, path, method, count)
                provenance.append(record)
                seeds.add(record["inference_seed"])
            table = _validate_table(_read_csv(path), "bayesian")
            if (
                table["inference_method"].iloc[0] != method
            ):
                raise ValueError(
                    f"Expected batch {method.upper()} forecasts in {path}."
                )
            if (
                "configured_observation_count" not in table
                or not pd.to_numeric(
                    table["configured_observation_count"], errors="raise"
                )
                .eq(count)
                .all()
            ):
                raise ValueError(
                    f"configured_observation_count must match filename count {count}: {path}"
                )
            _validate_observation_count_scores(table, path)
            if (
                record is not None
                and table["prediction_count"].max() > record["prediction_count"]
            ):
                raise ValueError(
                    f"Forecast horizons exceed metadata prediction_count: {path}"
                )
            summary = rolling.summarize_rolling_predictions(table)
            row = {
                field.name: getattr(summary, field.name)
                for field in dataclasses.fields(summary)
                if field.name != "per_horizon_table"
            }
            rhat = pd.to_numeric(
                table.get("mcmc_rhat_max", pd.Series(dtype=float)), errors="raise"
            )
            if not np.isfinite(rhat.dropna()).all():
                raise ValueError(f"mcmc_rhat_max must be finite or empty: {path}")
            row.update(
                observation_count=count,
                prediction_count=record["prediction_count"]
                if record is not None
                else int(table["prediction_count"].max()),
                inference_seed=record["inference_seed"]
                if record is not None
                else pd.NA,
                data_file=record["data_file"] if record is not None else pd.NA,
                rmse_m=float((table["position_error_m"] ** 2).mean() ** 0.5),
                mcmc_rhat_max=float(rhat.max()) if method == "mcmc" else np.nan,
            )
            row.update(_summarize_observation_count_diagnostics(table, method, path))
            rows.append(row)
            cohorts[f"{method.upper()} N={count}"] = table[
                [
                    "forecast_origin_seconds",
                    "horizon_step",
                    "horizon_seconds",
                    "x_actual",
                    "y_actual",
                ]
            ]
        if not rows:
            raise ValueError(
                f"No observation-count forecast CSV files found for {method.upper()}: {directory}"
            )
        if len(seeds) > 1:
            raise ValueError(f"Mixed inference_seed values in {directory}.")
        models[method.upper()] = (
            pd.DataFrame(rows).sort_values("observation_count").reset_index(drop=True)
        )
    for field in (
        "data_file",
        "prediction_count",
        "credible_interval",
        "position_noise_std_m",
        "position_noise_seed",
    ):
        known = {record[field] for record in provenance if field in record}
        if len(known) > 1:
            raise ValueError(
                f"Observation-count evaluations have different {field} values."
            )
    reference = next(iter(cohorts.values()))
    keys = ["forecast_origin_seconds", "horizon_step"]
    if any(
        not np.array_equal(reference[keys], table[keys]) for table in cohorts.values()
    ):
        raise ValueError(
            "Observation-count CSVs must contain identical forecast origins and complete horizons."
        )
    if len(cohorts) > 1:
        _align_forecasts(cohorts)
    common = None
    for table in models.values():
        counts = table["observation_count"].to_numpy()
        common = counts if common is None else np.intersect1d(common, counts)
    if common.size == 0:
        raise ValueError("Evaluations have no common observation counts.")
    if any(len(table) != len(common) for table in models.values()):
        warnings.warn(
            "Comparing only common observation counts; unmatched sizes are omitted.",
            UserWarning,
            stacklevel=2,
        )
    return {
        label: table[table["observation_count"].isin(common)].reset_index(drop=True)
        for label, table in models.items()
    }


def _summarize_observation_count_diagnostics(table, method, path):
    """Aggregate fit diagnostics once per window; incomplete evidence stays missing."""
    fields = (
        {
            "mcmc_rhat_max": ("mcmc_rhat_max_mean", "mean"),
            "mcmc_divergences": ("mcmc_divergences", "sum"),
            "mcmc_ess_bulk_min": ("mcmc_ess_bulk_min", "min"),
            "mcmc_ess_tail_min": ("mcmc_ess_tail_min", "min"),
            "mcmc_treedepth_hits": ("mcmc_treedepth_hits", "sum"),
        }
        if method == "mcmc"
        else {
            "vi_elbo_delta_mean": ("vi_elbo_delta_mean_max", "max"),
            "vi_elbo_delta_median": ("vi_elbo_delta_median_max", "max"),
            "vi_termination": ("vi_iteration_limit_rate", None),
        }
    )
    result = {}
    for field, (metric, aggregation) in fields.items():
        result[metric] = np.nan
        if field not in table:
            continue
        values = table[field]
        if field == "vi_termination":
            known = {
                "elbo_converged",
                "iteration_limit",
                "incomplete",
                "completed",
                "unavailable",
            }
            if not values.dropna().isin(known).all():
                raise ValueError(f"Invalid {field}: {path}")
        else:
            values = pd.to_numeric(values, errors="raise")
            defined = values.dropna()
            if not np.isfinite(defined).all() or (defined < 0).any():
                raise ValueError(f"{field} must be finite and non-negative: {path}")
            if aggregation == "sum" and not defined.eq(np.floor(defined)).all():
                raise ValueError(f"{field} must contain integer counts: {path}")
        if (values.groupby(table["window_index"]).nunique(dropna=False) > 1).any():
            raise ValueError(f"{field} must be constant within each window: {path}")
        selected = ~table["window_index"].duplicated()
        if "is_prior_predictive" in table:
            selected &= ~table["is_prior_predictive"]
        fits = values.loc[selected]
        if fits.empty or fits.isna().any():
            continue
        if field == "vi_termination":
            if not fits.eq("unavailable").any():
                result[metric] = float(fits.eq("iteration_limit").mean())
        else:
            result[metric] = float(fits.agg(aggregation))
    return result


def _validate_observation_count_metadata(record, path, method, count):
    """Reject stale provenance after replacement or manual changes to a CSV."""
    for field, value in evaluation.LEGACY_SCORE_DEFINITIONS.items():
        if field in record and record[field] != value:
            raise ValueError(f"Incompatible {field} in metadata: {path}.")
    required = {
        "sha256",
        "data_file",
        "inference_seed",
        "prediction_count",
        "inference_method",
        "observation_count",
    }
    if not required.issubset(record):
        raise ValueError(f"Incomplete metadata for {path}.")
    if record["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"CSV does not match its metadata: {path}.")
    if record["inference_method"] != method or record["observation_count"] != count:
        raise ValueError(
            f"Method or observation count does not match metadata: {path}."
        )
    for field, minimum in (("inference_seed", 0), ("prediction_count", 1)):
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid metadata {field}: {path}.")
    if not isinstance(record["data_file"], str) or not record["data_file"].strip():
        raise ValueError(f"Invalid metadata data_file: {path}.")
    for field in ("credible_interval", "position_noise_std_m"):
        if field not in record:
            continue
        value = record[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
        ):
            raise ValueError(f"Invalid metadata {field}: {path}.")
        if (field == "credible_interval" and not 0 < value < 1) or (
            field == "position_noise_std_m" and value < 0
        ):
            raise ValueError(f"Invalid metadata {field}: {path}.")
    if "position_noise_seed" in record:
        value = record["position_noise_seed"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid metadata position_noise_seed: {path}.")


def _validate_observation_count_scores(table, path):
    """Normalize CSV booleans and validate the additional rolling-score inputs."""
    required = {
        "radial_covered",
        "prediction_radius_m",
        "mean_marginal_interval_width_m",
        "converged",
        "mcmc_diagnostics_ok",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Missing forecast CSV columns {missing}: {path}")
    for field in (
        "radial_covered",
        "converged",
        "mcmc_diagnostics_ok",
        "is_prior_predictive",
    ):
        if field not in table:
            continue
        if field == "is_prior_predictive" and table[field].isna().all():
            table.drop(columns=field, inplace=True)
            continue
        if not table[field].dropna().isin([False, True]).all():
            raise ValueError(
                f"{field} must contain boolean flags or empty values: {path}"
            )
        if field in {"radial_covered", "is_prior_predictive"}:
            if table[field].isna().any():
                raise ValueError(f"{field} must not be missing: {path}")
            table[field] = table[field].astype(bool)
    for field in (
        "prediction_radius_m",
        "mean_marginal_interval_width_m",
    ):
        table[field] = pd.to_numeric(table[field], errors="raise")
        if not np.isfinite(table[field]).all() or (table[field] < 0).any():
            raise ValueError(f"{field} must be finite and non-negative: {path}")
    for field in ("converged", "mcmc_diagnostics_ok"):
        if (table.groupby("window_index")[field].nunique(dropna=False) > 1).any():
            raise ValueError(f"{field} must be constant within each window: {path}")
    table["horizon_step"] = table["horizon_step"].astype(int)


def run_observation_count_comparison(
    mcmc_dir=None,
    vi_dir=None,
    *,
    show=True,
    output_dir=None,
    show_points=True,
    show_summary_table=False,
    metric_y_scale="linear",
    plot_language="de",
):
    """Summarize saved forecast CSVs, export summary.csv, and plot without inference."""
    models = read_observation_count_evaluations(mcmc_dir, vi_dir)
    for method, directory in (("MCMC", mcmc_dir), ("VI", vi_dir)):
        if directory is not None:
            destination = Path(directory) / "summary.csv"
            if not evaluation.export_evaluation_csv(
                models[method], destination, summary=True
            ):
                raise OSError(f"Could not export summary CSV: {destination}")
    for label, table in models.items():
        print(f"\n{label} observation-count comparison:")
        print(
            table[
                ["observation_count", *runtime_plotting.OBSERVATION_COUNT_METRICS]
            ].to_string(index=False)
        )
    figures = runtime_plotting.plot_observation_count_comparison(
        models,
        show=show,
        output_dir=output_dir,
        show_points=show_points,
        show_summary_table=show_summary_table,
        metric_y_scale=metric_y_scale,
        plot_language=plot_language,
    )
    if not show:
        for figure, _ in figures:
            plt.close(figure)
    return models


def run_comparison(bayesian, imm, *, show=True, output_dir=None):
    """Report and plot already aligned forecasts using the shared metric style."""
    return run_model_comparison(
        {"bayesian_ctrv": bayesian, "imm": imm},
        labels={
            "bayesian_ctrv": f"Bayesian CTRV ({bayesian['inference_method'].iloc[0].upper()})",
            "imm": "IMM",
        },
        title="Bayesian CTRV vs. IMM",
        show=show,
        output_dir=output_dir,
    )


def run_model_comparison(
    models,
    *,
    show=True,
    output_dir=None,
    labels=None,
    title=None,
    show_points=True,
    show_mean_lines=True,
    show_summary_table=False,
    show_student_t_nlpd=False,
    metric_y_scale="linear",
    plot_language="en",
):
    """Report and plot each selected model on the same forecast cohort."""
    if len(models) < 2:
        raise ValueError("Select at least two CSV files for comparison.")
    first = next(iter(models.values()))
    print(f"Matched forecast origins: {first['forecast_origin_seconds'].nunique()}")
    print(f"Matched forecast positions: {len(first)}")
    summary, figures = runtime_plotting.plot_model_comparison(
        models,
        labels=labels,
        title=title,
        show=show,
        output_dir=output_dir,
        show_points=show_points,
        show_mean_lines=show_mean_lines,
        show_summary_table=show_summary_table,
        show_student_t_nlpd=show_student_t_nlpd,
        metric_y_scale=metric_y_scale,
        plot_language=plot_language,
    )
    print("\nMetrics for matched forecasts:")
    display = summary.copy()
    coverage_rows = display["metric"].str.startswith("joint_coverage_")
    for column in models:
        display[column] = [
            f"{value:.1%}" if coverage else f"{value:.3f}"
            for value, coverage in zip(display[column], coverage_rows, strict=True)
        ]
    print(display.to_string(index=False))
    if any(table["inference_method"].iloc[0] == "imm" for table in models.values()):
        distribution_note = (
            "For each forecast, Gaussian and Student-t NLPD use the same latent position "
            "mean and covariance. "
            "Energy Score and coverage use the Gaussian moment approximation. "
            if show_student_t_nlpd
            else "All distribution scores use the same latent Gaussian moment approximation. "
        )
        print(
            f"\nNote: {distribution_note}"
            "Point errors use the predictive mean; legacy CSVs may explicitly "
            "declare a different point estimate."
        )
        for name, table in models.items():
            print(f"Point forecast for {name}: {_point_estimate_name(table)}")
    print(
        "Runtime boundaries are shared; inference work and observation histories can differ."
    )
    print(
        "This descriptive comparison does not establish statistical significance or an overall winner."
    )
    if not show:
        for figure, _ in figures:
            plt.close(figure)
    return summary
