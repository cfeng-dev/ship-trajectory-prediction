"""Describe saved forecast-error growth; never rerun filtering or inference."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bayestraj.paths import project_path
from bayestraj.validation import bayesian_ctrv_evaluation as evaluation
from bayestraj.validation import growth_data, growth_plotting
from bayestraj.validation.growth_data import GrowthDataset
from bayestraj.validation.growth_fitting import GrowthFitConfig, fit_growth_curve

DEFAULT_REFERENCE_EXPONENTS = (0.5, 1.0, 1.5, 2.0, 2.5)
DEFAULT_HORIZON_RANGES = ((0, 30), (0, 60), (0, 120), (0, None))
METHOD_DIRECTORIES = {
    "imm": "imm",
    "smc": "ctrv_smc",
    "vi": "ctrv_vi",
    "mcmc": "ctrv_mcmc",
}
METRIC_DEFINITIONS = {
    "ADE": "mean Euclidean error over origins and positions 1..H",
    "FDE": "mean endpoint Euclidean error at H",
    "RMSE": "sqrt(mean squared Euclidean error over origins and positions 1..H)",
    "POSITION_RMSE": "sqrt(mean squared endpoint Euclidean error at H)",
    "SIGMA_POS": "mean over origins of sqrt(trace predictive position covariance at H)",
}


@dataclass(frozen=True)
class BootstrapConfig:
    """Moving-origin-block bootstrap; disabled by default, never IID over H."""

    replicates: int = 0
    block_length_origins: int | None = None
    confidence_level: float = 0.95
    seed: int = 42
    minimum_success_fraction: float = 0.8

    def __post_init__(self) -> None:
        for name in ("replicates", "seed", "block_length_origins"):
            value = getattr(self, name)
            if name == "block_length_origins" and value is None:
                continue
            minimum = 1 if name == "block_length_origins" else 0
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie between zero and one.")
        if not 0 < self.minimum_success_fraction <= 1:
            raise ValueError("minimum_success_fraction must lie in (0, 1].")


@dataclass(frozen=True)
class GrowthAnalysisResult:
    """Computed curves and fit tables, with standalone figure artifacts."""

    data: GrowthDataset
    fits: pd.DataFrame
    reference_comparison: pd.DataFrame
    figures: tuple


def moving_block_indices(
    count: int, length: int, generator: np.random.Generator
) -> np.ndarray:
    """Sample overlapping contiguous blocks, retaining original origin order."""
    if not 1 <= length <= count:
        raise ValueError("Bootstrap block length must lie between 1 and origin count.")
    starts = generator.integers(
        0, count - length + 1, size=int(np.ceil(count / length))
    )
    return (starts[:, None] + np.arange(length)).ravel()[:count]


def _validate_options(
    metrics: Sequence[str],
    references: Sequence[float],
    ranges: Sequence[tuple[float, float | None]],
) -> None:
    if (
        not metrics
        or len(set(metrics)) != len(metrics)
        or any(metric not in METRIC_DEFINITIONS for metric in metrics)
    ):
        raise ValueError(
            f"Select unique supported metrics: {tuple(METRIC_DEFINITIONS)}"
        )
    if (
        not references
        or len(set(references)) != len(references)
        or any(not np.isfinite(p) or p <= 0 for p in references)
    ):
        raise ValueError("Reference exponents must be unique positive finite numbers.")
    if not ranges:
        raise ValueError("Select at least one horizon range.")
    for lower, upper in ranges:
        if (
            not np.isfinite(lower)
            or lower < 0
            or (upper is not None and (not np.isfinite(upper) or upper <= lower))
        ):
            raise ValueError(
                "Horizon ranges need finite 0 <= lower < upper, or upper=None."
            )


def _minimum_overlap_block(
    raw: pd.DataFrame, *, include_training: bool = True
) -> int | None:
    """Bound observed overlap; initial training prehistory may be unavailable."""
    grouped = raw.groupby("forecast_origin_seconds", sort=True)
    starts = np.asarray(grouped.size().index, dtype=float)
    forecast_seconds = grouped.horizon_seconds.max().to_numpy(dtype=float)
    method = raw.inference_method.iloc[0]
    training_seconds = 0.0
    if include_training and method in {"vi", "mcmc"}:
        counts = raw.configured_observation_count.dropna()
        if counts.empty:
            return None
        lag = max(1, int(counts.max()) - 1)
        if len(starts) <= lag:
            return None
        # Retained-origin gaps/strides conservatively extend the observed span.
        training_seconds = float(np.max(starts[lag:] - starts[:-lag]))
    stop = np.searchsorted(
        starts, starts + forecast_seconds + training_seconds, side="left"
    )
    return max(1, int(np.max(stop - np.arange(len(starts)))))


def _bootstrap_exponent(
    raw: pd.DataFrame,
    selected: pd.DataFrame,
    metric: str,
    fit_config: GrowthFitConfig,
    options: BootstrapConfig,
) -> dict:
    result = dict(
        exponent_ci_lower=np.nan,
        exponent_ci_upper=np.nan,
        bootstrap_status="disabled",
        bootstrap_successes=0,
        bootstrap_replicates=options.replicates,
        bootstrap_block_length_origins=np.nan,
        bootstrap_overlap_assumption="not_requested",
    )
    if options.replicates == 0:
        return result
    if raw.empty:
        result["bootstrap_status"] = "unavailable_aggregated"
        return result
    horizons = selected.horizon_steps.to_numpy(dtype=int)
    raw = raw.loc[raw.horizon_steps.isin(horizons)]
    if raw.empty:
        result["bootstrap_status"] = "unavailable_origin_data"
        return result
    values = raw.pivot(
        index="forecast_origin_seconds", columns="horizon_steps", values=metric
    ).reindex(columns=horizons)
    times = raw.pivot(
        index="forecast_origin_seconds",
        columns="horizon_steps",
        values="horizon_seconds",
    ).reindex(columns=horizons)
    if (
        not np.isfinite(values.to_numpy()).all()
        or not np.isfinite(times.to_numpy()).all()
    ):
        result["bootstrap_status"] = "incomplete_origin_data"
        return result
    minimum_block = _minimum_overlap_block(raw)
    if minimum_block is None:
        if options.block_length_origins is None:
            result["bootstrap_status"] = "unavailable_training_overlap"
            result["bootstrap_overlap_assumption"] = "historical_window_not_observed"
            return result
        minimum_block = _minimum_overlap_block(raw, include_training=False)
        result["bootstrap_overlap_assumption"] = (
            "manual_block_unverified_training_prehistory"
        )
    else:
        result["bootstrap_overlap_assumption"] = (
            "conservative_observed_training_span_initial_prehistory_unavailable"
            if raw.inference_method.iloc[0] in {"vi", "mcmc"}
            else "forecast_overlap_online_dependence_may_extend_further"
        )
    block = options.block_length_origins or minimum_block
    if block < minimum_block:
        raise ValueError(
            f"Bootstrap block length {block} is shorter than forecast/training overlap ({minimum_block} origins)."
        )
    result["bootstrap_block_length_origins"] = block
    if len(values) < 4 * block:
        result["bootstrap_status"] = "insufficient_blocks"
        return result
    generator = np.random.default_rng(options.seed)
    exponents = []
    samples, sample_times = values.to_numpy(dtype=float), times.to_numpy(dtype=float)
    for _replicate in range(options.replicates):
        indices = moving_block_indices(len(samples), block, generator)
        selected_values = samples[indices]
        average = (
            np.sqrt(np.mean(selected_values**2, axis=0))
            if metric in {"RMSE", "POSITION_RMSE"}
            else np.mean(selected_values, axis=0)
        )
        fitted = fit_growth_curve(
            np.mean(sample_times[indices], axis=0), average, config=fit_config
        )
        if fitted["fit_status"] == "ok":
            exponents.append(float(fitted["exponent_b"]))
    result["bootstrap_successes"] = len(exponents)
    if len(exponents) < max(
        2, int(np.ceil(options.replicates * options.minimum_success_fraction))
    ):
        result["bootstrap_status"] = "insufficient_successful_fits"
        return result
    tail = (1 - options.confidence_level) / 2
    result.update(
        exponent_ci_lower=float(np.quantile(exponents, tail)),
        exponent_ci_upper=float(np.quantile(exponents, 1 - tail)),
        bootstrap_status="ok",
    )
    return result


def fit_growth_analysis(
    data: GrowthDataset,
    *,
    metrics: Sequence[str] = ("ADE", "FDE", "RMSE"),
    reference_exponents: Sequence[float] = DEFAULT_REFERENCE_EXPONENTS,
    fit_config: GrowthFitConfig | None = None,
    horizon_ranges_seconds: Sequence[
        tuple[float, float | None]
    ] = DEFAULT_HORIZON_RANGES,
    bootstrap: BootstrapConfig | None = None,
) -> pd.DataFrame:
    """Fit each model/metric/range; rank only references with fixed exponents."""
    _validate_options(metrics, reference_exponents, horizon_ranges_seconds)
    fit_config, bootstrap = (
        fit_config or GrowthFitConfig(),
        bootstrap or BootstrapConfig(),
    )
    rows = []
    for model, curve in data.curves.groupby("model", sort=False):
        curve = curve.sort_values("horizon_steps")
        raw = (
            data.origins.loc[data.origins.model == model]
            if not data.origins.empty
            else pd.DataFrame()
        )
        for metric in metrics:
            if metric not in curve:
                raise ValueError(f"Saved growth data do not contain metric {metric}.")
            for index, (lower, upper) in enumerate(horizon_ranges_seconds):
                selected = curve.loc[
                    (curve.horizon_seconds >= lower)
                    & (True if upper is None else curve.horizon_seconds < upper)
                ]
                finite = selected.loc[
                    np.isfinite(selected[metric]) & (selected[metric] >= 0)
                ]
                for exponent in (*reference_exponents, None):
                    row = fit_growth_curve(
                        selected.horizon_seconds,
                        selected[metric],
                        exponent=exponent,
                        config=fit_config,
                    )
                    if metric == "SIGMA_POS" and not np.isfinite(curve[metric]).any():
                        row.update(
                            fit_status="missing_uncertainty",
                            fit_message="No saved predictive covariance; enable EXPORT_UNCERTAINTY for future evaluation runs.",
                        )
                    row.update(
                        model=model,
                        metric=metric,
                        metric_definition=METRIC_DEFINITIONS[metric],
                        range_index=index,
                        range_label=f"{lower:g}–{upper:g} s"
                        if upper is not None
                        else f"{lower:g}–∞ s",
                        range_lower_seconds=lower,
                        range_upper_seconds=upper,
                        horizon_min_seconds=float(finite.horizon_seconds.min())
                        if len(finite)
                        else np.nan,
                        horizon_max_seconds=float(finite.horizon_seconds.max())
                        if len(finite)
                        else np.nan,
                        fit_offset=fit_config.fit_offset,
                        num_parameters=(1 if exponent is not None else 2)
                        + int(fit_config.fit_offset),
                        is_best_reference=False,
                        exponent_ci_lower=np.nan,
                        exponent_ci_upper=np.nan,
                        bootstrap_status="not_applicable_fixed_exponent"
                        if exponent is not None
                        else "disabled",
                        bootstrap_successes=0,
                        bootstrap_replicates=bootstrap.replicates,
                        bootstrap_block_length_origins=np.nan,
                        bootstrap_overlap_assumption="not_requested",
                    )
                    if exponent is None:
                        if row["fit_status"] == "ok":
                            row.update(
                                _bootstrap_exponent(
                                    raw, selected, metric, fit_config, bootstrap
                                )
                            )
                        elif bootstrap.replicates:
                            row["bootstrap_status"] = "fit_unavailable"
                    rows.append(row)
    fits = pd.DataFrame(rows)
    if fits.empty:
        raise ValueError("No growth curves available for fitting.")
    for _key, group in fits.groupby(["model", "metric", "range_index"], sort=False):
        valid = group.loc[
            (group.fit_function == "reference_power") & (group.fit_status == "ok")
        ]
        if not valid.empty:
            best = np.isclose(
                valid.fit_rmse, valid.fit_rmse.min(), rtol=1e-10, atol=1e-12
            )
            fits.loc[valid.index[best], "is_best_reference"] = True
    return fits


def _export_table(table: pd.DataFrame, path: Path) -> None:
    if not evaluation.export_evaluation_csv(table, path, summary=True):
        raise OSError(f"Could not export growth analysis: {path}")


def run_growth_analysis(
    input_dir: str | Path,
    output_dir: str | Path | None,
    figure_dir: str | Path | None,
    *,
    metrics: Sequence[str] = ("ADE", "FDE", "RMSE"),
    reference_exponents: Sequence[float] = DEFAULT_REFERENCE_EXPONENTS,
    fit_config: GrowthFitConfig | None = None,
    horizon_ranges_seconds: Sequence[
        tuple[float, float | None]
    ] = DEFAULT_HORIZON_RANGES,
    bootstrap: BootstrapConfig | None = None,
    show_plots: bool = True,
    save_plots: bool = False,
    save_csv: bool = True,
    plot_language: str = "de",
    uncertainty: bool = False,
    uncertainty_input_dirs: Sequence[str | Path] = (),
    plot_types: Sequence[str] | None = None,
    max_plots: int = 10,
    plot_range_index: int | None = None,
    dataset: GrowthDataset | None = None,
) -> GrowthAnalysisResult:
    """Analyze stored metrics; an existing dataset avoids rereading forecasts."""
    if save_csv and output_dir is None:
        raise ValueError("output_dir is required when saving CSV results.")
    if save_plots and figure_dir is None:
        raise ValueError("figure_dir is required when saving plots.")
    _validate_options(metrics, reference_exponents, horizon_ranges_seconds)
    if plot_language not in {"de", "en"}:
        raise ValueError("plot_language must be 'de' or 'en'.")
    selected_types = growth_plotting.validate_growth_plot_options(
        plot_types, max_plots, plot_range_index, uncertainty=uncertainty
    )
    data = dataset
    if data is None:
        data = (
            growth_data.read_uncertainty_growth_data(
                input_dir, fallback_dirs=uncertainty_input_dirs
            )
            if uncertainty
            else growth_data.read_growth_data(input_dir)
        )
    fits = fit_growth_analysis(
        data,
        metrics=metrics,
        reference_exponents=reference_exponents,
        fit_config=fit_config,
        horizon_ranges_seconds=horizon_ranges_seconds,
        bootstrap=bootstrap,
    )
    kind = "uncertainty" if uncertainty else "error"
    fits.insert(0, "analysis", kind)
    references = fits.loc[fits.fit_function == "reference_power"].copy()
    if save_csv:
        directory = Path(output_dir)
        _export_table(fits, directory / f"{kind}_growth_fit_summary.csv")
        _export_table(data.curves, directory / f"{kind}_growth_curves.csv")
        _export_table(data.audit, directory / f"{kind}_growth_input_audit.csv")
        destination = directory / "reference_function_comparison.csv"
        combined = references
        if destination.is_file():
            previous = pd.read_csv(destination)
            if "analysis" not in previous:
                raise ValueError(
                    "Existing reference comparison has no analysis column; choose another OUTPUT_DIR."
                )
            combined = pd.concat(
                [previous.loc[previous.analysis != kind], references], ignore_index=True
            )
        _export_table(combined, destination)
    print("\nGrowth-analysis input and cohort audit:")
    print(data.audit.to_string(index=False))
    print(
        "\nFree exponent fits (empirical characterization, not process identification):"
    )
    columns = [
        "model",
        "metric",
        "range_label",
        "exponent_b",
        "offset_c",
        "fit_rmse",
        "r_squared",
        "num_points",
        "fit_status",
        "bootstrap_status",
    ]
    print(fits.loc[fits.fit_function == "free_power", columns].to_string(index=False))
    print("\nBest fixed-exponent references (ranked separately from free-power fits):")
    print(
        fits.loc[
            fits.is_best_reference,
            ["model", "metric", "range_label", "exponent_b", "fit_rmse"],
        ].to_string(index=False)
    )
    if uncertainty and data.audit.uncertainty_status.eq("missing_uncertainty").any():
        print(
            "\nSome predictive covariances are unavailable. Enable EXPORT_UNCERTAINTY for future forecast evaluations; no inference was rerun."
        )
    figures = (
        growth_plotting.plot_growth_analysis(
            data.curves,
            fits,
            metrics=metrics,
            output_dir=Path(figure_dir) if save_plots else None,
            show=show_plots,
            plot_language=plot_language,
            uncertainty=uncertainty,
            plot_types=selected_types,
            max_plots=max_plots,
            plot_range_index=plot_range_index,
        )
        if show_plots or save_plots
        else ()
    )
    return GrowthAnalysisResult(data, fits, references, figures)


def run_method_growth_analysis(
    input_dir: str | Path,
    output_dir: str | Path | None,
    figure_dir: str | Path | None,
    *,
    inference_method: str,
    analyze_error: bool = True,
    analyze_uncertainty: bool = True,
    metrics: Sequence[str] = ("ADE", "FDE", "RMSE"),
    reference_exponents: Sequence[float] = DEFAULT_REFERENCE_EXPONENTS,
    fit_config: GrowthFitConfig | None = None,
    horizon_ranges_seconds: Sequence[
        tuple[float, float | None]
    ] = DEFAULT_HORIZON_RANGES,
    bootstrap: BootstrapConfig | None = None,
    show_plots: bool = True,
    save_plots: bool = False,
    save_csv: bool = True,
    plot_language: str = "de",
    uncertainty_input_dirs: Sequence[str | Path] = (),
    plot_types: Sequence[str] = growth_plotting.DEFAULT_GROWTH_PLOT_TYPES,
    uncertainty_plot_types: Sequence[str] = growth_plotting.DEFAULT_GROWTH_PLOT_TYPES,
    max_plots: int = 10,
    plot_range_index: int | None = None,
) -> dict[str, GrowthAnalysisResult]:
    """Analyze one method in its own directory, sharing data and the plot budget."""
    if inference_method not in METHOD_DIRECTORIES:
        raise ValueError(f"Select inference_method from {tuple(METHOD_DIRECTORIES)}.")
    if not analyze_error and not analyze_uncertainty:
        raise ValueError("Enable at least one growth analysis.")
    _validate_options(metrics, reference_exponents, horizon_ranges_seconds)
    if plot_language not in {"de", "en"}:
        raise ValueError("plot_language must be 'de' or 'en'.")
    for selected_types in (plot_types, uncertainty_plot_types):
        growth_plotting.validate_growth_plot_options(
            selected_types, max_plots, plot_range_index
        )
    loaded = growth_data.read_growth_data(input_dir)
    curves = loaded.curves.loc[
        loaded.curves.inference_method == inference_method
    ].copy()
    if curves.empty:
        raise ValueError(
            f"No saved forecasts for inference_method={inference_method!r}."
        )
    # Keep the loader's shared-origin cohort when selecting one method for fitting.
    models = set(curves.model)
    primary = GrowthDataset(
        curves,
        loaded.origins.loc[loaded.origins.model.isin(models)].copy()
        if not loaded.origins.empty
        else loaded.origins.copy(),
        loaded.audit.loc[loaded.audit.model.isin(models)].copy(),
    )
    method_dir = METHOD_DIRECTORIES[inference_method]
    options = dict(
        input_dir=input_dir,
        output_dir=None if output_dir is None else Path(output_dir) / method_dir,
        reference_exponents=reference_exponents,
        fit_config=fit_config,
        horizon_ranges_seconds=horizon_ranges_seconds,
        bootstrap=bootstrap,
        show_plots=show_plots,
        save_plots=save_plots,
        save_csv=save_csv,
        plot_language=plot_language,
        max_plots=max_plots,
        plot_range_index=plot_range_index,
    )
    results = {}
    if analyze_error:
        results["error"] = run_growth_analysis(
            **options,
            figure_dir=None
            if figure_dir is None
            else Path(figure_dir) / method_dir / "error",
            metrics=metrics,
            plot_types=plot_types,
            dataset=primary,
        )
    if analyze_uncertainty:
        remaining = max_plots - sum(len(result.figures) for result in results.values())
        uncertainty_data = growth_data.read_uncertainty_growth_data(
            input_dir, fallback_dirs=uncertainty_input_dirs, primary=primary
        )
        results["uncertainty"] = run_growth_analysis(
            **{
                **options,
                "show_plots": show_plots and remaining > 0,
                "save_plots": save_plots and remaining > 0,
                "max_plots": max(1, remaining),
            },
            figure_dir=None
            if figure_dir is None
            else Path(figure_dir) / method_dir / "uncertainty",
            metrics=("SIGMA_POS",),
            plot_types=uncertainty_plot_types,
            uncertainty=True,
            dataset=uncertainty_data,
        )
    return results


def run_configured_analysis(
    *, argv: Sequence[str] | None = None, **settings
) -> GrowthAnalysisResult | dict[str, GrowthAnalysisResult]:
    """Analyze and display saved results without offering file-export options."""
    method_analysis = "inference_method" in settings
    defaults = dict(
        metrics=("ADE", "FDE", "RMSE"),
        plot_language="de",
        show_plots=True,
    )
    if method_analysis:
        defaults.update(
            analyze_error=True,
            analyze_uncertainty=True,
            uncertainty_input_dirs=(project_path("results/model_evaluation"),),
            plot_types=growth_plotting.DEFAULT_GROWTH_PLOT_TYPES,
            uncertainty_plot_types=growth_plotting.DEFAULT_GROWTH_PLOT_TYPES,
        )
    for name, value in defaults.items():
        settings.setdefault(name, value)
    parser = argparse.ArgumentParser(
        description="Fit growth laws to saved forecast metrics; no new inference."
    )
    parser.add_argument("--input-dir", type=Path, default=settings["input_dir"])
    parser.add_argument("--metrics", nargs="+", default=settings["metrics"])
    parser.add_argument(
        "--language", choices=("de", "en"), default=settings["plot_language"]
    )
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--plot-types",
        nargs="+",
        choices=growth_plotting.GROWTH_PLOT_TYPES,
        default=settings.get("plot_types"),
    )
    parser.add_argument("--max-plots", type=int, default=settings.get("max_plots", 10))
    parser.add_argument(
        "--plot-range-index", type=int, default=settings.get("plot_range_index")
    )
    if method_analysis:
        parser.add_argument("--no-error", action="store_true")
        parser.add_argument("--no-uncertainty", action="store_true")
        parser.add_argument(
            "--uncertainty-plot-types",
            nargs="+",
            choices=growth_plotting.GROWTH_PLOT_TYPES,
            default=settings.get("uncertainty_plot_types"),
        )
    options = parser.parse_args(argv)
    settings.update(
        input_dir=options.input_dir,
        output_dir=None,
        figure_dir=None,
        save_plots=False,
        save_csv=False,
        metrics=options.metrics,
        plot_language=options.language,
        plot_types=options.plot_types,
        max_plots=options.max_plots,
        plot_range_index=options.plot_range_index,
    )
    settings["show_plots"] = settings["show_plots"] and not options.no_show
    if method_analysis:
        settings["analyze_error"] = settings["analyze_error"] and not options.no_error
        settings["analyze_uncertainty"] = (
            settings["analyze_uncertainty"] and not options.no_uncertainty
        )
        settings["uncertainty_plot_types"] = options.uncertainty_plot_types
        return run_method_growth_analysis(**settings)
    return run_growth_analysis(**settings)
