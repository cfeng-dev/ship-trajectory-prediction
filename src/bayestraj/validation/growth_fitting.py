"""Bounded empirical power-law fits in the original units of horizon seconds.

These are descriptive fits to horizon-level metrics. Optimizer covariance is not
a statistical confidence interval: horizon aggregates and overlapping forecasts
are generally dependent. No parameter uncertainty is inferred here.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeResult, least_squares

FitResult = dict[str, str | float | int | bool]


def _bounds(
    name: str, bounds: tuple[float, float], *, positive_finite: bool = False
) -> tuple[float, float]:
    """Validate optimizer bounds without assuming that offsets are observed."""
    try:
        lower, upper = (float(value) for value in bounds)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain exactly two numeric bounds.") from error
    if np.isnan(lower) or np.isnan(upper) or lower >= upper:
        raise ValueError(f"{name} must have strictly increasing, non-NaN bounds.")
    if positive_finite and (
        not np.isfinite(lower) or not np.isfinite(upper) or lower <= 0
    ):
        raise ValueError(f"{name} must contain positive finite bounds.")
    return lower, upper


def _finite(name: str, value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite.") from error
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


@dataclass(frozen=True)
class GrowthFitConfig:
    """Bounds and starts for ``c + a*t**b``, with ``t`` measured in seconds.

    Scaling and offset bounds apply to the physical coefficients, including when
    times are normalized internally. A fixed reference exponent need not lie in
    ``exponent_bounds``, which constrain only the freely estimated exponent.
    ``max_nfev`` applies to each optimizer start. The free fit uses several
    exponent starts to reduce sensitivity to offset/exponent tradeoffs.
    """

    fit_offset: bool = True
    exponent_bounds: tuple[float, float] = (0.05, 4.0)
    scaling_bounds: tuple[float, float] = (0.0, np.inf)
    offset_bounds: tuple[float, float] = (0.0, np.inf)
    initial_exponent: float = 1.0
    initial_scaling: float | None = None
    initial_offset: float | None = None
    max_nfev: int = 10000
    min_points: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.fit_offset, bool):
            raise ValueError("fit_offset must be a boolean.")
        exponent_bounds = _bounds(
            "exponent_bounds", self.exponent_bounds, positive_finite=True
        )
        scaling_bounds = _bounds("scaling_bounds", self.scaling_bounds)
        offset_bounds = _bounds("offset_bounds", self.offset_bounds)
        for name, limits in (
            ("exponent_bounds", exponent_bounds),
            ("scaling_bounds", scaling_bounds),
            ("offset_bounds", offset_bounds),
        ):
            object.__setattr__(self, name, limits)
        for name in ("max_nfev", "min_points"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
            object.__setattr__(self, name, int(value))
        for name, value, limits in (
            ("initial_exponent", self.initial_exponent, exponent_bounds),
            ("initial_scaling", self.initial_scaling, scaling_bounds),
            ("initial_offset", self.initial_offset, offset_bounds),
        ):
            if value is not None or name == "initial_exponent":
                numeric = _finite(name, value)
                if not limits[0] <= numeric <= limits[1]:
                    raise ValueError(f"{name} must lie within its parameter bounds.")
                object.__setattr__(self, name, numeric)


def predict_growth(
    times: ArrayLike, *, offset_c: float, scaling_a: float, exponent_b: float
) -> NDArray[np.float64]:
    """Evaluate a fitted power law, including ``t=0``, in the input's units.

    Horizons must be finite and nonnegative and the exponent must be positive.
    Logarithmic evaluation avoids overflow in ``t**b`` when the final product
    with ``a`` remains representable. Invalid inputs or an unrepresentable result
    raise ``ValueError``.
    """
    try:
        horizon = np.asarray(times, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("times must contain finite, nonnegative horizons.") from error
    if np.any(~np.isfinite(horizon)) or np.any(horizon < 0):
        raise ValueError("times must contain finite, nonnegative horizons.")
    offset = _finite("offset_c", offset_c)
    scaling = _finite("scaling_a", scaling_a)
    exponent = _finite("exponent_b", exponent_b)
    if exponent <= 0:
        raise ValueError("exponent_b must be positive.")
    growth = np.zeros_like(horizon)
    if scaling != 0:
        positive = horizon > 0
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                growth[positive] = np.sign(scaling) * np.exp(
                    np.log(abs(scaling)) + exponent * np.log(horizon[positive])
                )
                return offset + growth
        except FloatingPointError as error:
            raise ValueError(
                "The predicted growth exceeds floating-point range."
            ) from error
    return offset + growth


def _empty_result(exponent: float | None, fit_offset: bool) -> FitResult:
    """Keep unsuccessful fits compatible with successful summary rows."""
    return {
        "fit_function": "free_power" if exponent is None else "reference_power",
        "offset_c": np.nan if fit_offset else 0.0,
        "scaling_a": np.nan,
        "exponent_b": np.nan if exponent is None else exponent,
        "r_squared": np.nan,
        "fit_rmse": np.nan,
        "fit_mae": np.nan,
        "num_points": 0,
        "num_dropped": 0,
        "fit_status": "invalid_data",
        "fit_message": "",
        "parameter_bound_hit": False,
        "jacobian_rank": 0,
        "jacobian_condition": np.nan,
        "optimizer_nfev": 0,
    }


@dataclass
class _ScaledProblem:
    """A dimensionless problem with bounds on the physical coefficients."""

    log_times: NDArray[np.float64]
    log_relative_times: NDArray[np.float64]
    log_time_scale: float
    values: NDArray[np.float64]
    value_scale: float
    initial_b: float
    fixed_b: float | None
    config: GrowthFitConfig

    @property
    def scaling_unit(self) -> float:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            unit = float(
                np.exp(np.log(self.value_scale) - self.initial_b * self.log_time_scale)
            )
        if unit == 0:
            raise FloatingPointError("The physical scaling coefficient underflows.")
        return unit

    def unpack(self, parameters: NDArray[np.float64]) -> tuple[float, float, float]:
        offset = float(parameters[0]) if self.config.fit_offset else 0.0
        scaling = float(parameters[int(self.config.fit_offset)])
        exponent = float(parameters[-1]) if self.fixed_b is None else self.fixed_b
        return offset, scaling, exponent

    def feature(self, exponent: float) -> NDArray[np.float64]:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return np.exp(
                exponent * self.log_relative_times
                + (exponent - self.initial_b) * self.log_time_scale
            )

    def residual(self, parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        offset, scaling, exponent = self.unpack(parameters)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return offset + scaling * self.feature(exponent) - self.values

    def jacobian(self, parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        _, scaling, exponent = self.unpack(parameters)
        feature = self.feature(exponent)
        columns = []
        if self.config.fit_offset:
            columns.append(np.ones_like(feature))
        columns.append(feature)
        if self.fixed_b is None:
            columns.append(scaling * feature * self.log_times)
        return np.column_stack(columns)

    def starts_and_bounds(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        feature = self.feature(self.initial_b)
        design = (
            np.column_stack([np.ones_like(feature), feature])
            if self.config.fit_offset
            else feature[:, None]
        )
        starts = list(np.linalg.lstsq(design, self.values, rcond=None)[0])
        lower, upper = [], []
        parameters = [(self.config.scaling_bounds, self.scaling_unit)]
        explicit_starts = [self.config.initial_scaling]
        if self.config.fit_offset:
            parameters.insert(0, (self.config.offset_bounds, self.value_scale))
            explicit_starts.insert(0, self.config.initial_offset)
        with np.errstate(over="ignore", invalid="raise", divide="raise"):
            for index, ((limits, unit), explicit) in enumerate(
                zip(parameters, explicit_starts, strict=True)
            ):
                lower.append(limits[0] / unit)
                upper.append(limits[1] / unit)
                if explicit is not None:
                    starts[index] = explicit / unit
        if self.fixed_b is None:
            starts.append(self.initial_b)
            lower.append(self.config.exponent_bounds[0])
            upper.append(self.config.exponent_bounds[1])
        return (
            np.clip(np.asarray(starts), lower, upper),
            np.asarray(lower),
            np.asarray(upper),
        )


def _exponent_starts(config: GrowthFitConfig) -> list[float]:
    lower, upper = config.exponent_bounds
    candidates = [config.initial_exponent, 0.5, 1.0, 1.5, 2.0, 2.5]
    candidates.extend(np.linspace(lower, upper, 5))
    return list(dict.fromkeys(float(b) for b in candidates if lower <= b <= upper))


def _condition_diagnostics(
    problem: _ScaledProblem, parameters: NDArray[np.float64]
) -> tuple[int, float]:
    """Assess rank in centered, dimensionless coordinates, not physical units."""
    _, scaling, exponent = problem.unpack(parameters)
    feature = np.exp(exponent * problem.log_relative_times)
    amplitude = scaling * np.exp(
        (exponent - problem.initial_b) * problem.log_time_scale
    )
    columns = []
    if problem.config.fit_offset:
        columns.append(np.ones_like(feature))
    columns.append(feature)
    if problem.fixed_b is None:
        columns.append(amplitude * feature * problem.log_relative_times)
    jacobian = np.column_stack(columns)
    rank = int(np.linalg.matrix_rank(jacobian))
    return rank, float(np.linalg.cond(jacobian))


def fit_growth_curve(
    times: ArrayLike,
    values: ArrayLike,
    *,
    exponent: float | None = None,
    config: GrowthFitConfig | None = None,
) -> FitResult:
    """Fit ``c + a*t**b`` to nonnegative horizon-level metric observations.

    Set ``exponent`` for a fixed theoretical reference, or leave it ``None`` to
    estimate the exponent separately. The returned ``fit_rmse`` describes curve
    residuals, even if the metric being fitted is itself trajectory RMSE.

    Nonfinite/negative metric values and nonfinite/nonpositive times are dropped
    as pairs and counted. Malformed, insufficient, constant, unidentifiable, or
    nonconvergent data return an explicit failure row with NaN estimates. Invalid
    configuration and invalid fixed exponents raise ``ValueError``. At least one
    residual degree of freedom is required in addition to ``min_points``.
    Neither optimizer success nor a high R-squared establishes a physical law.
    """
    if config is None:
        config = GrowthFitConfig()
    if not isinstance(config, GrowthFitConfig):
        raise ValueError("config must be a GrowthFitConfig instance.")
    if exponent is not None:
        exponent = _finite("exponent", exponent)
        if exponent <= 0:
            raise ValueError("exponent must be positive.")
    row = _empty_result(exponent, config.fit_offset)
    try:
        horizon, metric = (
            np.asarray(times, dtype=float),
            np.asarray(values, dtype=float),
        )
    except (TypeError, ValueError, OverflowError) as error:
        row["fit_message"] = f"Cannot read numeric times and values: {error}"
        return row
    if horizon.ndim != 1 or metric.ndim != 1 or horizon.shape != metric.shape:
        row["fit_message"] = "times and values must be matching one-dimensional arrays."
        return row
    valid = np.isfinite(horizon) & (horizon > 0) & np.isfinite(metric) & (metric >= 0)
    row["num_points"] = int(np.count_nonzero(valid))
    row["num_dropped"] = int(valid.size - np.count_nonzero(valid))
    horizon, metric = horizon[valid], metric[valid]
    num_parameters = 1 + int(config.fit_offset) + int(exponent is None)
    required = max(config.min_points, num_parameters + 1)
    if horizon.size < required:
        row.update(
            fit_status="insufficient_data",
            fit_message=f"Need at least {required} valid points; found {horizon.size}.",
        )
        return row
    if np.unique(horizon).size < num_parameters:
        row.update(
            fit_status="not_identifiable",
            fit_message="Too few distinct horizons to identify all fitted parameters.",
        )
        return row
    value_scale = float(np.max(metric))
    if value_scale == 0 or np.ptp(metric / value_scale) <= 1e-12:
        row.update(
            fit_status="not_identifiable",
            fit_message="Constant metric values do not identify a growth law; R-squared is undefined.",
        )
        return row
    log_times = np.log(horizon)
    log_time_scale = float(np.max(log_times))
    scaled_values = metric / value_scale
    candidates = [exponent] if exponent is not None else _exponent_starts(config)
    successful: list[tuple[OptimizeResult, _ScaledProblem, np.ndarray, np.ndarray]] = []
    unsuccessful: list[OptimizeResult] = []
    failures = []
    for initial_b in candidates:
        problem = _ScaledProblem(
            log_times=log_times,
            log_relative_times=log_times - log_time_scale,
            log_time_scale=log_time_scale,
            values=scaled_values,
            value_scale=value_scale,
            initial_b=initial_b,
            fixed_b=exponent,
            config=config,
        )
        try:
            starts, lower, upper = problem.starts_and_bounds()
            optimized = least_squares(
                problem.residual,
                starts,
                jac=problem.jacobian,
                bounds=(lower, upper),
                x_scale="jac",
                max_nfev=config.max_nfev,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            if optimized.success and np.isfinite(optimized.cost):
                successful.append((optimized, problem, lower, upper))
            else:
                unsuccessful.append(optimized)
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            failures.append(str(error))
        except np.linalg.LinAlgError as error:
            failures.append(str(error))
    if not successful:
        if unsuccessful:
            best = min(unsuccessful, key=lambda fit: fit.cost)
            row.update(
                fit_status="not_converged",
                fit_message=str(best.message),
                optimizer_nfev=int(best.nfev),
            )
        else:
            row.update(
                fit_status="numerical_failure",
                fit_message="; ".join(dict.fromkeys(failures)),
            )
        return row
    optimized, problem, lower, upper = min(successful, key=lambda fit: fit[0].cost)
    offset, scaling, fitted_exponent = problem.unpack(optimized.x)
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            rank, condition = _condition_diagnostics(problem, optimized.x)
            physical_offset = offset * value_scale
            physical_scaling = scaling * problem.scaling_unit
            if not np.isfinite(physical_offset) or not np.isfinite(physical_scaling):
                raise FloatingPointError("Physical fit coefficients are not finite.")
            residual = problem.residual(optimized.x)
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        row.update(fit_status="numerical_failure", fit_message=str(error))
        return row
    row.update(
        jacobian_rank=rank,
        jacobian_condition=condition,
        optimizer_nfev=int(optimized.nfev),
    )
    if rank < num_parameters or not np.isfinite(condition) or condition > 1e12:
        row.update(
            fit_status="not_identifiable",
            fit_message="The dimensionless fit Jacobian is rank deficient or ill conditioned.",
        )
        return row
    bound_hit = bool(
        np.any(optimized.active_mask != 0)
        or np.any(np.isclose(optimized.x, lower, rtol=1e-7, atol=1e-8))
        or np.any(np.isclose(optimized.x, upper, rtol=1e-7, atol=1e-8))
    )
    message = str(optimized.message)
    if bound_hit:
        message += " A fitted parameter reached its bound; interpret constrained estimates cautiously."
    row.update(
        offset_c=float(physical_offset),
        scaling_a=float(physical_scaling),
        exponent_b=float(fitted_exponent),
        r_squared=float(
            1.0
            - np.sum(residual**2)
            / np.sum((scaled_values - np.mean(scaled_values)) ** 2)
        ),
        fit_rmse=float(value_scale * np.sqrt(np.mean(residual**2))),
        fit_mae=float(value_scale * np.mean(np.abs(residual))),
        fit_status="ok",
        fit_message=message,
        parameter_bound_hit=bound_hit,
    )
    return row
