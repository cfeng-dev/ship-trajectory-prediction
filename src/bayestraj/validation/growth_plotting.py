"""Scientific plots of empirical forecast growth and fitted power functions.

The input is already aggregated over forecast origins. This module neither
recomputes forecasts nor infers confidence intervals from aggregated values.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from unicodedata import normalize

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bayestraj.validation.runtime_plotting import (
    COMPARISON_PLOT_TEXT,
    RUNTIME_PLOT_STYLE,
    _comparison_series_colors,
    _comparison_subplots,
    _reserve_legend_headroom,
)

_TEXT = {
    "de": {
        "horizon": "Vorhersagehorizont [s]",
        "empirical": "Empirisches Fehlerwachstum",
        "empirical_uncertainty": "Empirisches Unsicherheitswachstum",
        "reference": "Vergleich angepasster Referenzfunktionen",
        "power_fit": "Analyse des Fehlerwachstums",
        "uncertainty_fit": "Analyse des Unsicherheitswachstums",
        "exponents": "Vergleich der Wachstumsexponenten",
        "residuals": "Fit-Residuen",
        "residual_label": "Empirisch − angepasst [m]",
        "log_log": "Wachstum in logarithmischer Darstellung",
        "uncertainty": "Positionsstreuung und Positionsfehler",
        "model": "Modell",
        "exponent": "Wachstumsexponent b",
        "empirical_label": "Empirisch",
        "best": "beste Referenz",
        "full": "Gesamter Horizont",
        "fit": "Fit",
        "power_function": "Potenzfunktion",
        "decimal_separator": ",",
        "unavailable": "n. v.",
        "fit_units": "$t$ in s; Ergebnis in m.",
        "offset_note": (
            "Mit Offset c entspricht die Steigung von log(f(t)) nicht direkt b."
        ),
        "coverage": "Joint Coverage bis H [%]",
        "coverage_line": "Joint {percent}%-Coverage bis H",
        "rmse": "Trajektorien-RMSE (bis H)",
        "position_rmse": "Positions-RMSE bei H",
        "uncertainty_note": (
            "Streuung: Mittelwert von √trace(P_pos) über Prognosestartpunkte."
        ),
    },
    "en": {
        "horizon": "Prediction horizon [s]",
        "empirical": "Empirical error growth",
        "empirical_uncertainty": "Empirical uncertainty growth",
        "reference": "Fitted reference-function comparison",
        "power_fit": "Error growth analysis",
        "uncertainty_fit": "Uncertainty growth analysis",
        "exponents": "Growth exponent comparison",
        "residuals": "Fit residuals",
        "residual_label": "Empirical − fitted [m]",
        "log_log": "Growth on logarithmic axes",
        "uncertainty": "Position dispersion and position error",
        "model": "Model",
        "exponent": "Growth exponent b",
        "empirical_label": "Empirical",
        "best": "best reference",
        "full": "Full horizon",
        "fit": "Fit",
        "power_function": "Power function",
        "decimal_separator": ".",
        "unavailable": "n/a",
        "fit_units": "$t$ in s; result in m.",
        "offset_note": (
            "With offset c, the slope of log(f(t)) does not directly equal b."
        ),
        "coverage": "Joint coverage through H [%]",
        "coverage_line": "Joint {percent}% coverage through H",
        "rmse": "Trajectory RMSE (through H)",
        "position_rmse": "Position RMSE at H",
        "uncertainty_note": ("Dispersion: mean √trace(P_pos) over forecast origins."),
    },
}
_REFERENCE_STYLES = (":", "--", "-.", (0, (5, 1, 1, 1)), (0, (8, 2)))
_RANGE_HATCHES = ("", "//", "..", "xx", "\\\\", "++")
_DISPLAY_OFFSET_ATOL_M = 1e-10  # Annotation only; curves retain the full fitted offset.
DEFAULT_GROWTH_PLOT_TYPES = ("power_fit", "exponents")
GROWTH_PLOT_TYPES = (
    "empirical",
    *DEFAULT_GROWTH_PLOT_TYPES,
    "reference",
    "residuals",
    "log_log",
    "uncertainty",
)


def validate_growth_plot_options(
    plot_types: Sequence[str] | None,
    max_plots: int,
    plot_range_index: int | None,
    *,
    uncertainty: bool = False,
) -> tuple[str, ...]:
    """Select plot families in priority order and enforce at most ten windows."""
    selected = (
        tuple(plot_types)
        if plot_types is not None
        else (
            *(("empirical",) if uncertainty else ()),
            *DEFAULT_GROWTH_PLOT_TYPES,
            *(("uncertainty",) if uncertainty else ()),
        )
    )
    if any(
        not isinstance(kind, str) or kind not in GROWTH_PLOT_TYPES for kind in selected
    ):
        raise ValueError(f"plot_types must select from {GROWTH_PLOT_TYPES}.")
    if len(set(selected)) != len(selected):
        raise ValueError("plot_types must not contain duplicates.")
    if (
        isinstance(max_plots, bool)
        or not isinstance(max_plots, (int, np.integer))
        or not 1 <= max_plots <= 10
    ):
        raise ValueError("max_plots must be an integer from 1 to 10.")
    if plot_range_index is not None and (
        isinstance(plot_range_index, bool)
        or not isinstance(plot_range_index, (int, np.integer))
        or plot_range_index < 0
    ):
        raise ValueError("plot_range_index must be a nonnegative integer or None.")
    return selected


class _PlotLimitReached(Exception):
    """Stop creating figures before opening a window beyond the selected limit."""


def _slug(value: object) -> str:
    ascii_value = normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_value.lower()).strip("_") or "unnamed"


def _metric_label(metric: str, text: dict[str, str]) -> str:
    names = {
        "RMSE": text["rmse"],
        "POSITION_RMSE": text["position_rmse"],
        "SIGMA_POS": "σ_pos",
    }
    return f"{names.get(metric, metric)} [m]"


def _curve(
    table: pd.DataFrame,
    metric: str,
    *,
    bounds: tuple[float, float] | None = None,
    positive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if metric not in table:
        return np.empty(0), np.empty(0)
    x = pd.to_numeric(table["horizon_seconds"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(table[metric], errors="coerce").to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0)
    if bounds is not None:
        valid &= (x >= bounds[0]) & (x <= bounds[1])
    if positive:
        valid &= (x > 0) & (y > 0)
    order = np.argsort(x[valid], kind="stable")
    return x[valid][order], y[valid][order]


def _fit_bounds(row: pd.Series) -> tuple[float, float]:
    return float(row["horizon_min_seconds"]), float(row["horizon_max_seconds"])


def _power(row: pd.Series, times: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return row["offset_c"] + row["scaling_a"] * times ** row["exponent_b"]


def _math_number(
    value: float, text: dict[str, str], *, decimals: int | None = None
) -> str:
    """Format localized MathText with four significant digits or fixed decimals."""
    number = f"{value:.4g}" if decimals is None else f"{value:.{decimals}f}"
    if text["decimal_separator"] == ",":
        number = number.replace(".", "{,}")
    if "e" not in number:
        return number
    mantissa, exponent = number.split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def _fit_label(row: pd.Series, text: dict[str, str]) -> str:
    exponent = _math_number(row.exponent_b, text, decimals=4)
    return f"{text['power_function']} ($b = {exponent}$)"


def _negligible_offset(row: pd.Series) -> bool:
    return abs(row.offset_c) <= _DISPLAY_OFFSET_ATOL_M


def _fit_quality(row: pd.Series, text: dict[str, str]) -> str:
    """Report stored fit diagnostics without recomputing them from plotted points."""
    parts = []
    for name, field, decimals, unit in (
        ("$R^2$", "r_squared", 4, ""),
        ("Fit-RMSE", "fit_rmse", None, " m"),
    ):
        try:
            value = float(row.get(field, np.nan))
        except (TypeError, ValueError):
            value = np.nan
        if not np.isfinite(value):
            parts.append(f"{name} = {text['unavailable']}")
        else:
            number = _math_number(value, text, decimals=decimals)
            parts.append(
                f"$R^2 = {number}$"
                if field == "r_squared"
                else f"{name} = ${number}${unit}"
            )
    return "; ".join(parts)


def _fit_note(
    rows: Sequence[tuple[str, pd.Series]],
    metric: str,
    labels: dict[str, str],
    text: dict[str, str],
) -> str:
    """Show fitted coefficients for each displayed curve, with seconds and meters."""
    symbol = {
        "SIGMA_POS": r"\sigma_{\mathrm{pos}}",
        "POSITION_RMSE": r"\mathrm{RMSE}_{\mathrm{pos}}",
    }.get(metric, rf"\mathrm{{{metric}}}")
    equations = []
    for model, row in rows:
        exponent = _math_number(row.exponent_b, text, decimals=4)
        relation = "="
        if _negligible_offset(row):
            scale = _math_number(row.scaling_a, text)
            expression = rf"{scale}\,t^{{{exponent}}}"
            if row.offset_c != 0:
                relation = r"\approx"
        else:
            offset = _math_number(row.offset_c, text)
            scale = _math_number(abs(row.scaling_a), text)
            sign = "+" if row.scaling_a >= 0 else "-"
            expression = rf"{offset} {sign} {scale}\,t^{{{exponent}}}"
        prefix = f"{labels[model]}: " if len(rows) > 1 else ""
        equations.append(prefix + rf"$\widehat{{{symbol}}}(t) {relation} {expression}$")
        equations.append(_fit_quality(row, text))
    return "\n".join([*equations, text["fit_units"]]) if equations else ""


def _fit_line(axis: Axes, row: pd.Series, *, positive: bool = False, **options) -> None:
    lower, upper = _fit_bounds(row)
    times = np.linspace(max(0.0, lower), upper, 200)
    values = _power(row, times)
    valid = np.isfinite(times) & np.isfinite(values)
    if positive:
        valid &= (times > 0) & (values > 0)
    if valid.any():
        axis.plot(times[valid], values[valid], **options)


def _valid_fits(fits: pd.DataFrame) -> pd.DataFrame:
    if fits.empty:
        return fits
    required = {
        "model",
        "metric",
        "fit_function",
        "fit_status",
        "range_index",
        "horizon_min_seconds",
        "horizon_max_seconds",
        "offset_c",
        "scaling_a",
        "exponent_b",
    }
    missing = required.difference(fits.columns)
    if missing:
        raise ValueError(f"Fit table is missing required columns: {sorted(missing)}")
    table = fits.copy()
    numeric = [
        "offset_c",
        "scaling_a",
        "exponent_b",
        "horizon_min_seconds",
        "horizon_max_seconds",
    ]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    valid = (table["fit_status"] == "ok") & np.isfinite(table[numeric]).all(axis=1)
    valid &= table["horizon_max_seconds"] >= table["horizon_min_seconds"]
    valid &= table["horizon_max_seconds"] >= 0
    table = table.loc[valid]
    finite_predictions = [
        np.isfinite(_power(row, np.asarray(_fit_bounds(row)))).all()
        for _, row in table.iterrows()
    ]
    return table.loc[np.asarray(finite_predictions, dtype=bool)]


def _range_name(rows: pd.DataFrame, text: dict[str, str]) -> str:
    lower = rows["horizon_min_seconds"].min()
    upper = rows["horizon_max_seconds"].max()
    return f"{lower:g}–{upper:g} s".replace(".", text["decimal_separator"])


def _analysis_title(
    metric: str,
    models: dict[str, pd.DataFrame],
    rows: pd.DataFrame,
    text: dict[str, str],
) -> str:
    """Omit the interval for full-horizon fits; otherwise use evaluated bounds."""
    metric_name = {
        "SIGMA_POS": r"$\sigma_{\mathrm{pos}}$",
        "POSITION_RMSE": text["position_rmse"],
    }.get(metric, metric)
    kind = "uncertainty_fit" if metric == "SIGMA_POS" else "power_fit"
    title = f"{text[kind]} ({metric_name})"
    if rows.empty:
        return title
    rows = rows.loc[rows.model.isin(models)]
    for model, selected in rows.groupby("model", sort=False):
        times, _values = _curve(models[model], metric)
        if not times.size:
            continue
        lower = selected.horizon_min_seconds.min()
        upper = selected.horizon_max_seconds.max()
        if (lower > times.min() and not np.isclose(lower, times.min())) or (
            upper < times.max() and not np.isclose(upper, times.max())
        ):
            return f"{title} · {_range_name(rows, text)}"
    return title


class _Figures:
    """Apply the shared comparison appearance and close batch figures promptly."""

    def __init__(
        self, output_dir: Path | None, show: bool, language: str, max_plots: int
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.show = show
        self.text = _TEXT[language]
        self.language = language
        self.max_plots = max_plots
        self.items: list[tuple[Figure, Axes]] = []
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def check_limit(self) -> None:
        if len(self.items) >= self.max_plots:
            raise _PlotLimitReached

    def new(self) -> tuple[Figure, Axes]:
        self.check_limit()
        return _comparison_subplots(figsize=RUNTIME_PLOT_STYLE.speed_figure_size)

    def finish(
        self,
        figure: Figure,
        axis: Axes,
        name: str,
        title: str,
        ylabel: str,
        *,
        note: str = "",
        categorical: bool = False,
    ) -> None:
        style = RUNTIME_PLOT_STYLE
        figure.set_label(name)
        figure.suptitle(
            title, fontsize=style.title_font_size, fontweight=style.title_font_weight
        )
        for panel in figure.axes:
            panel.tick_params(labelsize=style.axis_tick_font_size)
            panel.set_axisbelow(True)
            panel.grid(True, color="0.7", alpha=0.2)
            if panel is axis:
                panel.set_ylabel(ylabel, fontsize=style.axis_label_font_size)
            if (panel.lines or panel.patches) and panel.get_legend() is None:
                panel.legend(loc="upper right", fontsize=9)
        figure.axes[-1].set_xlabel(
            self.text["model"] if categorical else self.text["horizon"],
            fontsize=style.axis_label_font_size,
        )
        bottom = 0.01
        if note:
            footer = figure.text(
                0.5, 0.02, note, ha="center", va="bottom", fontsize=9, linespacing=1.4
            )
            figure.canvas.draw()
            bounds = footer.get_window_extent(figure.canvas.get_renderer())
            footer_top = bounds.transformed(figure.transFigure.inverted()).y1
            bottom = max(0.08, footer_top + 0.02)
        rect = (0, bottom, 1, 0.95)
        figure.tight_layout(rect=rect)
        if len(figure.axes) == 1 and axis.get_legend() is not None:
            _reserve_legend_headroom(figure, axis, axis.get_legend(), layout_rect=rect)
        try:
            if self.output_dir is not None:
                figure.savefig(
                    self.output_dir / f"{name}.png", dpi=150, bbox_inches="tight"
                )
            self.items.append((figure, axis))
            if self.show:
                plt.show(block=True)
        finally:
            plt.close(figure)


def _plot_range_fits(
    figures: _Figures,
    models: dict[str, pd.DataFrame],
    labels: dict[str, str],
    colors: dict[str, str],
    metric: str,
    fits: pd.DataFrame,
    plot_types: Sequence[str],
) -> None:
    text = figures.text
    for range_index, rows in fits.groupby("range_index", sort=True):
        range_name = _range_name(rows, text)
        range_key = f"range_{_slug(range_index)}_{_slug(range_name)}"
        reference = (
            rows.loc[rows.fit_function == "reference_power"]
            if "reference" in plot_types
            else rows.iloc[:0]
        )
        for model_index, (model, table) in enumerate(models.items()):
            selected = reference.loc[reference.model == model].sort_values("exponent_b")
            if selected.empty:
                continue
            bounds = (
                selected.horizon_min_seconds.min(),
                selected.horizon_max_seconds.max(),
            )
            x, y = _curve(table, metric, bounds=bounds)
            if not x.size:
                continue
            figure, axis = figures.new()
            axis.plot(
                x, y, color=colors[model], linewidth=2, label=text["empirical_label"]
            )
            for index, (_, row) in enumerate(selected.iterrows()):
                best = row.get("is_best_reference", False)
                best = pd.notna(best) and bool(best)
                label = _fit_label(row, text)
                if best:
                    label += f" ({text['best']})"
                _fit_line(
                    axis,
                    row,
                    color="0.25",
                    linestyle=_REFERENCE_STYLES[index % len(_REFERENCE_STYLES)],
                    linewidth=2 if best else 1.3,
                    label=label,
                )
            figures.finish(
                figure,
                axis,
                f"reference_{_slug(metric)}_model_{model_index}_{_slug(model)}_{range_key}",
                f"{text['reference']} ({metric})\n{labels[model]} · {range_name}",
                _metric_label(metric, text),
            )

        free = rows.loc[rows.fit_function == "free_power"]
        usable = []
        for model, table in models.items():
            selected = free.loc[free.model == model]
            if selected.empty:
                continue
            row = selected.iloc[0]
            x, y = _curve(table, metric, bounds=_fit_bounds(row))
            if x.size:
                usable.append((model, row, x, y))
        if not usable:
            continue
        if "power_fit" in plot_types:
            figure, axis = figures.new()
            for model, table in models.items():
                model_rows = rows.loc[rows.model == model]
                bounds_rows = model_rows if not model_rows.empty else rows
                bounds = (
                    bounds_rows.horizon_min_seconds.min(),
                    bounds_rows.horizon_max_seconds.max(),
                )
                x, y = _curve(table, metric, bounds=bounds)
                if x.size:
                    axis.plot(x, y, color=colors[model], label=labels[model])
            for _model, row, _x, _y in usable:
                _fit_line(
                    axis,
                    row,
                    color="black",
                    linestyle="--",
                    label=_fit_label(row, text),
                )
            figures.finish(
                figure,
                axis,
                f"power_fit_{_slug(metric)}_{range_key}",
                _analysis_title(metric, models, free, text),
                _metric_label(metric, text),
                note=_fit_note(
                    [(model, row) for model, row, _x, _y in usable],
                    metric,
                    labels,
                    text,
                ),
            )
        if "residuals" in plot_types:
            figure, axis = figures.new()
            for model, row, x, y in usable:
                residuals = y - _power(row, x)
                valid = np.isfinite(residuals)
                axis.plot(
                    x[valid], residuals[valid], color=colors[model], label=labels[model]
                )
            axis.axhline(0, color="0.35", linestyle=":", linewidth=1)
            figures.finish(
                figure,
                axis,
                f"residuals_{_slug(metric)}_{range_key}",
                f"{text['residuals']} ({metric}) · {range_name}",
                text["residual_label"],
            )


def _plot_exponents(
    figures: _Figures,
    models: dict[str, pd.DataFrame],
    labels: dict[str, str],
    colors: dict[str, str],
    metric: str,
    fits: pd.DataFrame,
) -> None:
    free = fits.loc[fits.fit_function == "free_power"]
    if free.empty:
        return
    model_names = [model for model in models if model in set(free.model)]
    if not model_names:
        return
    groups = list(free.groupby("range_index", sort=True))
    width = 0.8 / len(groups)
    figure, axis = figures.new()
    handles = []
    for range_offset, (_range_index, rows) in enumerate(groups):
        hatch = _RANGE_HATCHES[range_offset % len(_RANGE_HATCHES)]
        handles.append(
            Patch(
                facecolor="0.8",
                edgecolor="0.3",
                hatch=hatch,
                label=_range_name(rows, figures.text),
            )
        )
        for model_index, model in enumerate(model_names):
            selected = rows.loc[rows.model == model]
            if selected.empty:
                continue
            row = selected.iloc[0]
            center = model_index + (range_offset - (len(groups) - 1) / 2) * width
            axis.bar(
                center,
                row.exponent_b,
                width=width,
                color=colors[model],
                edgecolor="0.3",
                linewidth=0.6,
                hatch=hatch,
            )
            lower = row.get("exponent_ci_lower", np.nan)
            upper = row.get("exponent_ci_upper", np.nan)
            if (
                pd.notna(lower)
                and pd.notna(upper)
                and np.isfinite([lower, upper]).all()
                and lower <= row.exponent_b <= upper
            ):
                axis.errorbar(
                    center,
                    row.exponent_b,
                    yerr=[[row.exponent_b - lower], [upper - row.exponent_b]],
                    fmt="none",
                    color="0.2",
                    capsize=3,
                )
    axis.set_xticks(
        range(len(model_names)),
        [labels[model].replace(" (", "\n(", 1) for model in model_names],
    )
    axis.legend(handles=handles, loc="upper right", fontsize=9)
    figures.finish(
        figure,
        axis,
        f"exponents_{_slug(metric)}",
        f"{figures.text['exponents']} ({metric})",
        figures.text["exponent"],
        categorical=True,
    )


def _plot_log(
    figures: _Figures,
    models: dict[str, pd.DataFrame],
    labels: dict[str, str],
    colors: dict[str, str],
    metric: str,
    fits: pd.DataFrame,
) -> None:
    empirical = [
        (model, *_curve(table, metric, positive=True))
        for model, table in models.items()
    ]
    if not any(x.size for _, x, _ in empirical):
        return
    figure, axis = figures.new()
    axis.set_xscale("log")
    axis.set_yscale("log")
    shown_fits = []
    for model, x, y in empirical:
        if not x.size:
            continue
        axis.plot(x, y, color=colors[model], label=labels[model])
        if fits.empty:
            continue
        full_x, _ = _curve(models[model], metric)
        selected = fits.loc[(fits.model == model) & (fits.fit_function == "free_power")]
        for _, row in selected.iterrows():
            lower, upper = _fit_bounds(row)
            if (lower <= full_x.min() or np.isclose(lower, full_x.min())) and (
                upper >= full_x.max() or np.isclose(upper, full_x.max())
            ):
                _fit_line(
                    axis,
                    row,
                    positive=True,
                    color="black",
                    linestyle="--",
                    label=_fit_label(row, figures.text),
                )
                shown_fits.append((model, row))
                break
    figures.finish(
        figure,
        axis,
        f"log_log_{_slug(metric)}",
        _analysis_title(
            metric,
            models,
            pd.DataFrame([row for _model, row in shown_fits]),
            figures.text,
        ),
        _metric_label(metric, figures.text),
        note="\n".join(
            filter(
                None,
                (
                    _fit_note(shown_fits, metric, labels, figures.text),
                    figures.text["offset_note"],
                ),
            )
        ),
    )


def _plot_uncertainty(
    figures: _Figures,
    models: dict[str, pd.DataFrame],
    labels: dict[str, str],
    colors: dict[str, str],
) -> None:
    text = figures.text
    for model_index, (model, table) in enumerate(models.items()):
        sx, sigma = _curve(table, "SIGMA_POS")
        rx, rmse = _curve(table, "POSITION_RMSE")
        if not sx.size or not rx.size:
            continue
        figures.check_limit()
        coverage = [
            (percent, *_curve(table, f"joint_coverage_{percent}"))
            for percent in (50, 90)
        ]
        coverage = [(percent, x, y) for percent, x, y in coverage if x.size]
        if coverage:
            with plt.ioff():
                figure, (axis, coverage_axis) = plt.subplots(
                    2, 1, sharex=True, figsize=(10, 9)
                )
            for percent, x, y in coverage:
                coverage_axis.plot(
                    x,
                    y * 100,
                    color=colors[model],
                    linestyle="-" if percent == 50 else "--",
                    label=text["coverage_line"].format(percent=percent),
                )
            for percent, _x, _y in coverage:
                coverage_axis.axhline(
                    percent,
                    color="0.4",
                    linestyle=":" if percent == 50 else "-.",
                    label=COMPARISON_PLOT_TEXT[figures.language]["nominal"].format(
                        percent=percent
                    ),
                )
            coverage_axis.set_ylabel(
                text["coverage"], fontsize=RUNTIME_PLOT_STYLE.axis_label_font_size
            )
            coverage_axis.set_ylim(0, 100)
        else:
            figure, axis = figures.new()
        mean_label = COMPARISON_PLOT_TEXT[figures.language]["mean"]
        axis.plot(
            sx,
            sigma,
            color=colors[model],
            label=f"σ_pos = {mean_label} √trace(P_pos)",
        )
        axis.plot(
            rx, rmse, color=colors[model], linestyle="--", label=text["position_rmse"]
        )
        figures.finish(
            figure,
            axis,
            f"uncertainty_model_{model_index}_{_slug(model)}",
            f"{text['uncertainty']}\n{labels[model]}",
            "Position [m]",
            note=text["uncertainty_note"],
        )


def plot_growth_analysis(
    curves: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    metrics: Sequence[str],
    output_dir: Path | None = None,
    show: bool = True,
    plot_language: str = "de",
    uncertainty: bool = False,
    plot_types: Sequence[str] | None = None,
    max_plots: int = 10,
    plot_range_index: int | None = None,
) -> tuple[tuple[Figure, Axes], ...]:
    """Plot empirical growth, successful fits, exponents and fit residuals.

    ``curves`` contains one row per model/horizon with actual mean horizon time
    in ``horizon_seconds``. ``fits`` contains numerical parameters, actual fit
    bounds, and ``range_index``/``range_label``. Failed fits are omitted. An
    optional uncertainty panel compares mean predictive position dispersion
    with endpoint position RMSE; coverage columns are prefix means through H.
    Defaults focus on one free-fit interval and exponent comparisons across all
    intervals. Pure empirical error curves are available in the existing horizon
    comparison and are opt-in here. At most ten figures are created. Each window
    is displayed until closed before the next figure is created; returned figure
    objects are closed after viewing or batch rendering.
    """
    if plot_language not in _TEXT:
        raise ValueError("plot_language must be 'de' or 'en'.")
    selected_types = validate_growth_plot_options(
        plot_types, max_plots, plot_range_index, uncertainty=uncertainty
    )
    if curves.empty or not selected_types:
        return ()
    required = {"model", "inference_method", "horizon_seconds"}
    missing = required.difference(curves.columns)
    if missing:
        raise ValueError(
            f"Growth curves are missing required columns: {sorted(missing)}"
        )
    models = dict(tuple(curves.groupby("model", sort=False)))
    colors = dict(
        zip(models, _comparison_series_colors(list(models.values())), strict=True)
    )
    labels = {
        model: str(model).replace(
            "Bayesian CTRV", COMPARISON_PLOT_TEXT[plot_language]["bayesian_model"], 1
        )
        for model in models
    }
    valid_fits = _valid_fits(fits)
    figures = _Figures(output_dir, show, plot_language, max_plots)
    try:
        # Prioritize families across metrics so detail plots cannot crowd them out.
        for kind in selected_types:
            if kind == "uncertainty":
                _plot_uncertainty(figures, models, labels, colors)
                continue
            for metric in dict.fromkeys(metrics):
                empirical = [
                    (model, *_curve(table, metric)) for model, table in models.items()
                ]
                if not any(x.size for _, x, _ in empirical):
                    continue
                selected = (
                    valid_fits
                    if valid_fits.empty
                    else valid_fits.loc[valid_fits.metric == metric]
                )
                if kind == "empirical":
                    figure, axis = figures.new()
                    for model, x, y in empirical:
                        if x.size:
                            axis.plot(x, y, color=colors[model], label=labels[model])
                    title = figures.text[
                        "empirical_uncertainty"
                        if metric == "SIGMA_POS"
                        else "empirical"
                    ]
                    figures.finish(
                        figure,
                        axis,
                        f"empirical_{_slug(metric)}",
                        f"{title} ({metric})",
                        _metric_label(metric, figures.text),
                    )
                elif kind == "log_log":
                    _plot_log(figures, models, labels, colors, metric, selected)
                elif not selected.empty:
                    if kind == "exponents":
                        _plot_exponents(
                            figures, models, labels, colors, metric, selected
                        )
                    else:
                        index = plot_range_index
                        if index is None:
                            ranges = selected.groupby("range_index").agg(
                                lower=("horizon_min_seconds", "min"),
                                upper=("horizon_max_seconds", "max"),
                            )
                            index = (
                                (ranges.upper - ranges.lower)
                                .sort_values(kind="stable")
                                .index[-1]
                            )
                        chosen = selected.loc[selected.range_index == index]
                        if not chosen.empty:
                            _plot_range_fits(
                                figures, models, labels, colors, metric, chosen, (kind,)
                            )
    except _PlotLimitReached:
        print(
            f"Diagrammlimit erreicht ({max_plots}); Auswahl über PLOT_TYPES anpassen."
            if plot_language == "de"
            else f"Plot limit reached ({max_plots}); adjust PLOT_TYPES to change the selection."
        )
    return tuple(figures.items)
