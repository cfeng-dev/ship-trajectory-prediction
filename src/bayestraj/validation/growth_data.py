"""Read saved forecast growth curves without rerunning trajectory inference."""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bayestraj.validation import comparison, prediction_horizons

ERROR_METRICS = ("ADE", "FDE", "RMSE", "POSITION_RMSE")
UNCERTAINTY_METRIC = "SIGMA_POS"
MODEL_FILE_PATTERN = re.compile(r"imm|bayesian_ctrv_(?:smc|vi_\d+|mcmc_\d+)")
COVARIANCE_COLUMNS = ("position_cov_xx_m2", "position_cov_xy_m2", "position_cov_yy_m2")


@dataclass(frozen=True)
class GrowthDataset:
    """Per-H curves, retained per-origin statistics, and a source/cohort audit."""

    curves: pd.DataFrame
    origins: pd.DataFrame
    audit: pd.DataFrame


def _model_label(table: pd.DataFrame) -> str:
    method = str(table.inference_method.iloc[0])
    if method not in prediction_horizons.METHOD_LABELS:
        raise ValueError(f"Unsupported inference method: {method}")
    label = prediction_horizons.METHOD_LABELS[method]
    return comparison.runtime_plotting.comparison_model_label(label, table)


def _covariance_sigma(table: pd.DataFrame) -> np.ndarray:
    """Validate saved position moments; never estimate spread from point errors."""
    names = COVARIANCE_COLUMNS
    if not set(names).issubset(table.columns):
        names = ("cov_xx", "cov_xy", "cov_yy")
    if not set(names).issubset(table.columns):
        if "position_sigma_m" not in table:
            return np.full(len(table), np.nan)
        sigma = table.position_sigma_m.to_numpy(dtype=float)
        if not np.isfinite(sigma).all() or np.any(sigma < 0):
            raise ValueError("Saved position_sigma_m must be finite and nonnegative.")
        return sigma
    xx, xy, yy = (table[name].to_numpy(dtype=float) for name in names)
    if not np.isfinite(np.column_stack((xx, xy, yy))).all():
        raise ValueError("Predictive covariance must contain finite entries.")
    scale = np.maximum(np.maximum(np.abs(xx), np.abs(yy)), 1.0)
    if (
        np.any(xx < -1e-10 * scale)
        or np.any(yy < -1e-10 * scale)
        or np.any(xx * yy - xy**2 < -1e-10 * scale**2)
    ):
        raise ValueError(
            "Predictive position covariance must be positive semidefinite."
        )
    sigma = np.sqrt(np.maximum(xx + yy, 0.0))
    if "position_sigma_m" in table and not np.allclose(
        sigma, table.position_sigma_m.to_numpy(dtype=float), rtol=1e-8, atol=1e-9
    ):
        raise ValueError("position_sigma_m disagrees with its predictive covariance.")
    return sigma


def _normalize_compact(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Keep prefix errors separate from endpoint errors and covariance."""
    result = table[
        ["forecast_origin_seconds", "horizon_steps", "horizon_seconds"]
    ].copy()
    result["model"] = label
    result["inference_method"] = table.inference_method.to_numpy()
    result["configured_observation_count"] = (
        table.configured_observation_count.to_numpy()
    )
    for metric, source in (("ADE", "ade_m"), ("FDE", "fde_m"), ("RMSE", "rmse_m")):
        result[metric] = table[source].to_numpy(dtype=float)
    result["POSITION_RMSE"] = table.fde_m.to_numpy(dtype=float)
    result["SIGMA_POS"] = _covariance_sigma(table)
    for field in ("joint_coverage_50", "joint_coverage_90"):
        result[field] = table[field].to_numpy(dtype=float)
    result["uncertainty_source"] = (
        table.uncertainty_source.to_numpy()
        if "uncertainty_source" in table
        else "saved_position_covariance"
    )
    return result


def _normalize_position_forecasts(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Reduce complete saved position forecasts to every available prefix."""
    maximum = int(table.horizon_step.max())
    counts = table.groupby("forecast_origin_seconds").horizon_step.nunique()
    table = table.loc[
        table.forecast_origin_seconds.isin(counts.index[counts == maximum])
    ]
    if table.empty:
        raise ValueError(f"No complete position forecasts remain for {label}.")
    batches = []
    for _origin, group in table.groupby("forecast_origin_seconds", sort=True):
        group = group.sort_values("horizon_step").copy()
        if not np.array_equal(group.horizon_step.to_numpy(), np.arange(1, maximum + 1)):
            raise ValueError(
                "Saved forecasts must contain consecutive unique horizons."
            )
        h = group.horizon_step.to_numpy(dtype=int)
        error = group.position_error_m.to_numpy(dtype=float)
        prefix = pd.DataFrame(
            {
                "model": label,
                "inference_method": group.inference_method.to_numpy(),
                "configured_observation_count": group.get(
                    "configured_observation_count", np.nan
                ),
                "forecast_origin_seconds": group.forecast_origin_seconds.to_numpy(),
                "horizon_steps": h,
                "horizon_seconds": group.horizon_seconds.to_numpy(dtype=float),
                "ADE": np.cumsum(error) / h,
                "FDE": error,
                "RMSE": np.sqrt(np.cumsum(error**2) / h),
                "POSITION_RMSE": error,
                "SIGMA_POS": _covariance_sigma(group),
                "joint_coverage_50": np.cumsum(
                    group.joint_covered_50.to_numpy(dtype=float)
                )
                / h,
                "joint_coverage_90": np.cumsum(
                    group.joint_covered_90.to_numpy(dtype=float)
                )
                / h,
                "uncertainty_source": "imm_analytic_mixture"
                if group.inference_method.iloc[0] == "imm"
                else "saved_position_covariance",
                "target_x": group.x_actual.to_numpy(dtype=float),
                "target_y": group.y_actual.to_numpy(dtype=float),
            }
        )
        batches.append(prefix)
    return pd.concat(batches, ignore_index=True)


def aggregate_origin_metrics(origins: pd.DataFrame) -> pd.DataFrame:
    """Aggregate whole-origin rows, preserving prefix and endpoint RMSE meanings."""
    rows = []
    for (model, h), group in origins.groupby(["model", "horizon_steps"], sort=False):
        row = {
            "model": model,
            "inference_method": group.inference_method.iloc[0],
            "configured_observation_count": group.configured_observation_count.iloc[0],
            "horizon_steps": int(h),
            "horizon_seconds": float(group.horizon_seconds.mean()),
            "min_horizon_seconds": float(group.horizon_seconds.min()),
            "max_horizon_seconds": float(group.horizon_seconds.max()),
            "n_origins": int(group.forecast_origin_seconds.nunique()),
        }
        for metric in (
            *ERROR_METRICS,
            "SIGMA_POS",
            "joint_coverage_50",
            "joint_coverage_90",
        ):
            values = group[metric].to_numpy(dtype=float)
            # Missing covariance must not silently change the averaging cohort.
            row[metric] = (
                float(np.sqrt(np.mean(values**2)))
                if metric in {"RMSE", "POSITION_RMSE"}
                else float(np.mean(values))
            )
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["model", "horizon_steps"])
        .reset_index(drop=True)
    )


def _align_origins(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Use one complete origin cohort for every model and every displayed H."""
    common = None
    for table in tables.values():
        for _horizon, group in table.groupby("horizon_steps", sort=False):
            ids = group.forecast_origin_seconds.unique()
            common = ids if common is None else np.intersect1d(common, ids)
    if common is None or not len(common):
        raise ValueError("Saved growth data have no common forecast origins.")
    aligned = {
        model: table.loc[table.forecast_origin_seconds.isin(common)]
        .sort_values(["forecast_origin_seconds", "horizon_steps"])
        .reset_index(drop=True)
        for model, table in tables.items()
    }
    reference = next(iter(aligned.values()))
    keys = ["forecast_origin_seconds", "horizon_steps"]
    for model, table in aligned.items():
        if not np.array_equal(reference[keys].to_numpy(), table[keys].to_numpy()):
            raise ValueError(
                f"Models need identical complete horizons at shared origins: {model}"
            )
        if not np.allclose(
            reference.horizon_seconds, table.horizon_seconds, rtol=0, atol=1e-6
        ):
            raise ValueError("Models need matching horizon_seconds at shared origins.")
        if (
            {"target_x", "target_y"}.issubset(reference.columns)
            and {"target_x", "target_y"}.issubset(table.columns)
            and not np.allclose(
                reference[["target_x", "target_y"]],
                table[["target_x", "target_y"]],
                rtol=0,
                atol=1e-6,
            )
        ):
            raise ValueError("Saved forecasts must use the same reference positions.")
    omitted = {
        label: table.forecast_origin_seconds.nunique() - len(common)
        for label, table in tables.items()
    }
    if any(omitted.values()):
        warnings.warn(
            f"Using {len(common)} common origins; omitted unmatched origins: {omitted}",
            UserWarning,
            stacklevel=2,
        )
    return aligned


def _assemble(
    tables: dict[str, pd.DataFrame], paths: dict[str, str], *, metadata: bool
) -> GrowthDataset:
    original_counts = {
        label: table.forecast_origin_seconds.nunique()
        for label, table in tables.items()
    }
    aligned = _align_origins(tables)
    audit = []
    for label, table in aligned.items():
        available = np.isfinite(table.SIGMA_POS).all()
        audit.append(
            dict(
                model=label,
                source_file=paths[label],
                cohort_status="verified_shared_origins",
                origin_count=int(table.forecast_origin_seconds.nunique()),
                original_origin_count=int(original_counts[label]),
                omitted_origin_count=int(
                    original_counts[label] - table.forecast_origin_seconds.nunique()
                ),
                horizon_count=int(table.horizon_steps.nunique()),
                metadata_status="validated_where_present"
                if metadata
                else "no_source_provenance_metadata",
                uncertainty_status="available" if available else "missing_uncertainty",
                time_source="saved_target_minus_origin_seconds",
            )
        )
    origins = pd.concat(aligned.values(), ignore_index=True)
    return GrowthDataset(
        aggregate_origin_metrics(origins), origins, pd.DataFrame(audit)
    )


def _read_aggregated(path: Path) -> GrowthDataset:
    table = pd.read_csv(path)
    required = {
        "model",
        "prediction_count",
        "mean_horizon_seconds",
        "ade_m",
        "fde_m",
        "rmse_m",
    }
    if table.empty or not required.issubset(table.columns):
        raise ValueError(f"Aggregated growth CSV needs columns: {sorted(required)}")
    curves = table.rename(
        columns={
            "prediction_count": "horizon_steps",
            "mean_horizon_seconds": "horizon_seconds",
            "ade_m": "ADE",
            "fde_m": "FDE",
            "rmse_m": "RMSE",
            "window_count": "n_origins",
        }
    ).copy()
    fields = ["horizon_steps", "horizon_seconds", "ADE", "FDE", "RMSE"]
    for name in fields:
        curves[name] = pd.to_numeric(curves[name], errors="raise")
    if (
        not np.isfinite(curves[fields].to_numpy(dtype=float)).all()
        or (curves[fields] < 0).any().any()
        or (curves.horizon_seconds <= 0).any()
    ):
        raise ValueError(
            "Aggregated growth metrics need finite nonnegative errors and positive times."
        )
    if curves.duplicated(["model", "horizon_steps"]).any():
        raise ValueError("Duplicate aggregated model/horizon rows.")
    for field in (
        "POSITION_RMSE",
        "SIGMA_POS",
        "n_origins",
        "joint_coverage_50",
        "joint_coverage_90",
        "configured_observation_count",
        "min_horizon_seconds",
        "max_horizon_seconds",
    ):
        if field not in curves:
            curves[field] = np.nan
    if "inference_method" not in curves:
        curves["inference_method"] = curves.model.map(
            lambda label: (
                "imm"
                if label == "IMM"
                else next(
                    (
                        method
                        for method in ("smc", "vi", "mcmc")
                        if method.upper() in label
                    ),
                    "unknown",
                )
            )
        )
    audit = pd.DataFrame(
        [
            dict(
                model=label,
                source_file=str(path),
                cohort_status="not_verifiable_aggregated",
                origin_count=np.nan,
                original_origin_count=np.nan,
                omitted_origin_count=np.nan,
                horizon_count=int(group.horizon_steps.nunique()),
                metadata_status="not_verifiable_aggregated",
                uncertainty_status=(
                    "available"
                    if np.isfinite(group.SIGMA_POS).all()
                    else "missing_uncertainty"
                ),
                time_source="saved_mean_horizon_seconds",
            )
            for label, group in curves.groupby("model", sort=False)
        ]
    )
    warnings.warn(
        "Only aggregated metrics are available; shared origins and bootstrap confidence intervals cannot be verified.",
        UserWarning,
        stacklevel=2,
    )
    return GrowthDataset(
        curves.sort_values(["model", "horizon_steps"]).reset_index(drop=True),
        pd.DataFrame(),
        audit,
    )


def read_growth_data(input_dir: str | Path) -> GrowthDataset:
    """Read compact, wide, legacy-prefix, or explicitly aggregated saved results."""
    source = Path(input_dir)
    if source.is_file():
        return _read_aggregated(source)
    if not source.is_dir():
        raise ValueError(f"Growth-analysis input directory does not exist: {source}")
    files = sorted(
        path for path in source.glob("*.csv") if MODEL_FILE_PATTERN.fullmatch(path.stem)
    )
    tables, paths = {}, {}
    if files:
        compact = "horizon_steps" in pd.read_csv(files[0], nrows=0).columns
        if compact:
            # Retain existing cross-model metadata, hash and cohort checks.
            prediction_horizons.read_prediction_horizon_evaluations(source)
            records = prediction_horizons._read_metadata(source)
            for path in files:
                table, _method, _count = prediction_horizons._read_compact_metrics(
                    path, records.get(path.name)
                )
                label = _model_label(table)
                if label in tables:
                    raise ValueError(f"Duplicate growth model configuration: {label}")
                tables[label] = _normalize_compact(table, label)
                paths[label] = str(path)
            return _assemble(tables, paths, metadata=bool(records))
        for path in files:
            raw = pd.read_csv(path)
            table = comparison._validate_table(raw, str(raw.model_variant.iloc[0]))
            label = _model_label(table)
            if label in tables:
                raise ValueError(f"Duplicate growth model configuration: {label}")
            tables[label] = _normalize_position_forecasts(table, label)
            paths[label] = str(path)
        return _assemble(tables, paths, metadata=False)
    legacy = list(prediction_horizons._forecast_step_files(source))
    if legacy:
        prediction_horizons.read_prediction_horizon_evaluations(source)
        batches: dict[str, list[pd.DataFrame]] = {}
        for count, path in legacy:
            raw = pd.read_csv(path)
            table = comparison._validate_table(raw, str(raw.model_variant.iloc[0]))
            label = _model_label(table)
            table = table.loc[table.prediction_count == count]
            if table.empty:
                continue
            reduced = _normalize_position_forecasts(table, label)
            batches.setdefault(label, []).append(
                reduced.loc[reduced.horizon_steps == count]
            )
            paths[label] = str(source / "forecast_step_*" / path.name)
        tables = {
            label: pd.concat(parts, ignore_index=True)
            for label, parts in batches.items()
        }
        return _assemble(
            tables, paths, metadata=bool(prediction_horizons._read_metadata(source))
        )
    summary = source / prediction_horizons.FORECAST_SUMMARY_FILENAME
    if summary.is_file():
        return _read_aggregated(summary)
    raise ValueError(f"No saved horizon evaluations found in {source}.")


def read_uncertainty_growth_data(
    input_dir: str | Path,
    *,
    fallback_dirs: Sequence[str | Path] = (),
    primary: GrowthDataset | None = None,
) -> GrowthDataset:
    """Use saved covariance sources without mixing different forecast runs."""
    if primary is None:
        primary = read_growth_data(input_dir)
    curves = {
        label: group.copy()
        for label, group in primary.curves.groupby("model", sort=False)
    }
    origins = (
        {
            label: group.copy()
            for label, group in primary.origins.groupby("model", sort=False)
        }
        if not primary.origins.empty
        else {}
    )
    audit = primary.audit.set_index("model").copy()
    for directory in fallback_dirs:
        if all(np.isfinite(curve.SIGMA_POS).any() for curve in curves.values()):
            break
        if not Path(directory).is_dir():
            continue
        saved = read_growth_data(directory)
        for label, group in saved.curves.groupby("model", sort=False):
            if (
                label not in curves
                or np.isfinite(curves[label].SIGMA_POS).any()
                or not np.isfinite(group.SIGMA_POS).any()
            ):
                continue
            keys = ["forecast_origin_seconds", "horizon_steps"]
            requested = origins.get(label, pd.DataFrame())
            candidate = (
                saved.origins.loc[saved.origins.model == label]
                if not saved.origins.empty
                else pd.DataFrame()
            )
            shared = (
                requested[keys + ["horizon_seconds"]].merge(
                    candidate[keys + ["horizon_seconds"]],
                    on=keys,
                    suffixes=("_requested", "_saved"),
                    validate="one_to_one",
                )
                if not requested.empty and not candidate.empty
                else pd.DataFrame()
            )
            if shared.empty or not np.allclose(
                shared.horizon_seconds_requested,
                shared.horizon_seconds_saved,
                rtol=0,
                atol=1e-6,
            ):
                warnings.warn(
                    f"Ignoring unmatched covariance source for {label}: {directory}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            candidate = candidate.merge(shared[keys], on=keys, validate="one_to_one")
            # Error and covariance both come from this source, never another run.
            curves[label] = aggregate_origin_metrics(candidate)
            origins[label] = candidate
            audit.loc[label] = saved.audit.set_index("model").loc[label]
            audit.loc[label, "origin_count"] = (
                candidate.forecast_origin_seconds.nunique()
            )
            audit.loc[label, "omitted_origin_count"] = (
                audit.loc[label, "original_origin_count"]
                - audit.loc[label, "origin_count"]
            )
            audit.loc[label, "horizon_count"] = candidate.horizon_steps.nunique()
            audit.loc[label, "metadata_status"] = (
                "fallback_source_run_not_cross_matched"
            )
    available = [
        label for label, curve in curves.items() if np.isfinite(curve.SIGMA_POS).any()
    ]
    if len(available) > 1 and all(
        label in origins and not origins[label].empty for label in available
    ):
        shared_horizons = set.intersection(
            *[
                set(
                    origins[label].loc[
                        np.isfinite(origins[label].SIGMA_POS), "horizon_steps"
                    ]
                )
                for label in available
            ]
        )
        if not shared_horizons:
            raise ValueError("Uncertainty sources have no common forecast horizons.")
        tables = {
            label: origins[label].loc[
                origins[label].horizon_steps.isin(shared_horizons)
                & np.isfinite(origins[label].SIGMA_POS)
            ]
            for label in available
        }
        if any(
            len(shared_horizons) < curves[label].horizon_steps.nunique()
            for label in available
        ):
            warnings.warn(
                "Using common uncertainty horizons across saved covariance sources.",
                UserWarning,
                stacklevel=2,
            )
        aligned = _assemble(
            tables,
            {label: str(audit.loc[label, "source_file"]) for label in available},
            metadata=False,
        )
        for label in available:
            curves[label] = aligned.curves.loc[aligned.curves.model == label].copy()
            origins[label] = aligned.origins.loc[aligned.origins.model == label].copy()
            for field in (
                "cohort_status",
                "origin_count",
                "original_origin_count",
                "omitted_origin_count",
                "horizon_count",
            ):
                audit.loc[label, field] = aligned.audit.set_index("model").loc[
                    label, field
                ]
    return GrowthDataset(
        pd.concat(curves.values(), ignore_index=True),
        pd.concat(origins.values(), ignore_index=True) if origins else pd.DataFrame(),
        audit.reset_index(),
    )
