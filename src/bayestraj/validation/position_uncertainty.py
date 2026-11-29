"""Predictive position spread from paired latent position draws."""

from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

import bayestraj.validation.metrics as metrics


class _PredictiveFit(Protocol):
    def stan_variable(self, variable_name: str) -> NDArray[np.float64]: ...


def predictive_position_covariances(
    x_samples: ArrayLike,
    y_samples: ArrayLike,
    *,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Return one 2x2 covariance per horizon, preserving paired x/y draws.

    Arrays have shape ``(draw, horizon)``. Unweighted covariance uses ``n - 1``,
    matching the existing latent-position moment estimator. Optional nonnegative
    draw weights are normalized and use the reliability-weight correction
    ``1 - sum(w**2)`` (effective sample size ``1 / sum(w**2)``). At least two
    positive weights are required. This estimates predictive position spread,
    rather than uncertainty of its estimated mean; no sensor noise is added.

    Pass weights only when they belong to these exact forecast draws. Current
    SMC forecasts already resample their weighted posterior and need no weights.
    """
    if weights is None:
        return metrics.latent_position_moments(x_samples, y_samples)[1]
    x, y = (np.asarray(values, dtype=float) for values in (x_samples, y_samples))
    if (
        x.ndim != 2
        or y.shape != x.shape
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "Latent forecasts need finite paired (draw, horizon) positions."
        )
    weight = np.asarray(weights, dtype=float)
    if (
        weight.shape != (len(x),)
        or not np.isfinite(weight).all()
        or np.any(weight < 0)
        or np.count_nonzero(weight) < 2
    ):
        raise ValueError(
            "Forecast weights need at least two finite positive draw weights."
        )
    weight = weight / weight.max()
    weight /= weight.sum()
    denominator = 1.0 - np.sum(weight**2)
    if denominator <= np.finfo(float).eps:
        raise ValueError("Forecast weights have fewer than two effective draws.")
    positions = np.stack((x, y), axis=-1)
    centered = positions - np.einsum("s,shi->hi", weight, positions)
    return np.einsum("s,shi,shj->hij", weight, centered, centered) / denominator


def attach_predictive_position_covariance(
    table: pd.DataFrame, fit: _PredictiveFit
) -> None:
    """Attach optional latent covariance to the current scored forecast table.

    A fit may explicitly expose ``prediction_sample_weights`` for its returned
    forecast draws. Filter-particle weights are never reused after resampling.
    The existing CmdStan and SMC forecast interfaces expose unweighted draws.
    """
    covariances = predictive_position_covariances(
        fit.stan_variable("x_prediction"),
        fit.stan_variable("y_prediction"),
        weights=getattr(fit, "prediction_sample_weights", None),
    )
    if len(covariances) != len(table):
        raise ValueError("Position covariance must match the scored forecast horizons.")
    table["cov_xx"] = covariances[:, 0, 0]
    table["cov_xy"] = covariances[:, 0, 1]
    table["cov_yy"] = covariances[:, 1, 1]
    table["uncertainty_source"] = "posterior_predictive_samples"
