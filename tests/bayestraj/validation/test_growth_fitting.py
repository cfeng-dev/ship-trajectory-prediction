"""Numerical and diagnostic contracts for empirical growth-curve fitting."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import bayestraj.validation.growth_fitting as fitting


@pytest.mark.parametrize("exponent", [0.5, 1.0, 1.5, 2.0, 2.5, 3.7])
def test_free_power_recovers_known_offset_and_exponent(exponent):
    times = np.linspace(1.0, 120.0, 30)
    values = 2.7 + 0.14 * times**exponent

    result = fitting.fit_growth_curve(times, values)

    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["fit_function"] == "free_power"
    assert result["offset_c"] == pytest.approx(2.7, rel=2e-5)
    assert result["scaling_a"] == pytest.approx(0.14, rel=2e-5)
    assert result["exponent_b"] == pytest.approx(exponent, abs=2e-6)
    assert result["r_squared"] == pytest.approx(1.0)
    assert result["num_points"] == 30
    assert result["num_dropped"] == 0
    assert not result["parameter_bound_hit"]
    assert not any("confidence" in key or "covariance" in key for key in result)


@pytest.mark.parametrize("exponent", [0.5, 1.0, 1.5, 2.0, 2.5])
def test_reference_curve_fits_scaling_and_offset_with_exponent_fixed(exponent):
    times = np.linspace(2.0, 70.0, 12)
    values = 3.4 + 0.8 * times**exponent

    result = fitting.fit_growth_curve(times, values, exponent=exponent)

    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["fit_function"] == "reference_power"
    assert result["exponent_b"] == exponent
    assert result["offset_c"] == pytest.approx(3.4, rel=1e-6)
    assert result["scaling_a"] == pytest.approx(0.8, rel=1e-7)
    assert result["fit_rmse"] < 1e-7


@pytest.mark.parametrize("fixed_exponent", [None, 1.7])
def test_zero_offset_option_keeps_offset_exactly_zero(fixed_exponent):
    times = np.linspace(1.0, 60.0, 20)
    values = 0.3 * times**1.7
    result = fitting.fit_growth_curve(
        times,
        values,
        exponent=fixed_exponent,
        config=fitting.GrowthFitConfig(fit_offset=False),
    )

    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["offset_c"] == 0.0
    assert result["exponent_b"] == pytest.approx(1.7, abs=1e-7)
    assert result["scaling_a"] == pytest.approx(0.3, rel=1e-7)


@pytest.mark.parametrize("time_scale", [1e-8, 1e8])
def test_time_scaling_preserves_original_second_coefficient(time_scale):
    dimensionless_times = np.linspace(1.0, 100.0, 24)
    times = dimensionless_times * time_scale
    expected_a = 0.7 / time_scale**1.8
    values = 4.0 + 0.7 * dimensionless_times**1.8

    result = fitting.fit_growth_curve(times, values)

    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["exponent_b"] == pytest.approx(1.8, abs=2e-6)
    assert result["scaling_a"] == pytest.approx(expected_a, rel=2e-5)
    assert not result["parameter_bound_hit"]
    np.testing.assert_allclose(
        fitting.predict_growth(
            times,
            offset_c=result["offset_c"],
            scaling_a=result["scaling_a"],
            exponent_b=result["exponent_b"],
        ),
        values,
        rtol=1e-6,
    )


def test_fit_filters_nonpositive_times_and_invalid_metric_values():
    valid_times = np.arange(1.0, 7.0)
    times = np.r_[valid_times, 0.0, -1.0, np.inf, np.nan, 8.0, 9.0, 10.0]
    values = np.r_[2.0 + 3.0 * valid_times, 2.0, 2.0, 2.0, 2.0, -1.0, np.nan, np.inf]

    result = fitting.fit_growth_curve(times, values, exponent=1.0)

    assert result["fit_status"] == "ok"
    assert result["num_points"] == 6
    assert result["num_dropped"] == 7
    assert result["offset_c"] == pytest.approx(2.0)
    assert result["scaling_a"] == pytest.approx(3.0)


def test_fit_diagnostics_measure_curve_residuals():
    times = np.arange(1.0, 9.0)
    values = 4.0 + 2.0 * times + np.array([0.3, -0.2, 0.1, 0.4, -0.5, 0.1, -0.1, 0.2])

    result = fitting.fit_growth_curve(times, values, exponent=1.0)
    predicted = fitting.predict_growth(
        times,
        offset_c=result["offset_c"],
        scaling_a=result["scaling_a"],
        exponent_b=result["exponent_b"],
    )
    residual = values - predicted

    assert result["fit_status"] == "ok"
    assert result["fit_rmse"] == pytest.approx(np.sqrt(np.mean(residual**2)))
    assert result["fit_mae"] == pytest.approx(np.mean(np.abs(residual)))
    assert result["r_squared"] == pytest.approx(
        1.0 - np.sum(residual**2) / np.sum((values - values.mean()) ** 2)
    )


def test_constrained_exponent_and_scaling_are_flagged():
    times = np.linspace(1.0, 20.0, 25)
    result = fitting.fit_growth_curve(
        times,
        2.0 + 0.5 * times**2,
        config=fitting.GrowthFitConfig(exponent_bounds=(0.05, 1.5)),
    )
    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["exponent_b"] == pytest.approx(1.5, abs=1e-7)
    assert result["parameter_bound_hit"]

    fixed_result = fitting.fit_growth_curve(
        times,
        2.0 + 3.0 * times,
        exponent=1.0,
        config=fitting.GrowthFitConfig(scaling_bounds=(0.0, 1.0)),
    )
    assert fixed_result["fit_status"] == "ok"
    assert fixed_result["scaling_a"] == pytest.approx(1.0, abs=1e-7)
    assert fixed_result["parameter_bound_hit"]


@pytest.mark.parametrize("fixed_exponent", [None, 1.0])
def test_constant_data_do_not_claim_an_identifiable_growth_law(fixed_exponent):
    result = fitting.fit_growth_curve(
        np.arange(1.0, 10.0), np.full(9, 3.0), exponent=fixed_exponent
    )
    assert result["fit_status"] == "not_identifiable"
    assert np.isnan(result["r_squared"])
    assert np.isnan(result["scaling_a"])
    assert "constant" in result["fit_message"].lower()


def test_repeated_horizons_cannot_identify_offset_scaling_and_exponent():
    result = fitting.fit_growth_curve([1.0] * 6, np.arange(1.0, 7.0))
    assert result["fit_status"] == "not_identifiable"
    assert np.isnan(result["exponent_b"])


def test_insufficient_data_returns_a_result_row():
    result = fitting.fit_growth_curve([1.0, 2.0, 0.0], [2.0, 3.0, 0.0], exponent=1.5)
    assert result["fit_status"] == "insufficient_data"
    assert result["num_points"] == 2
    assert result["num_dropped"] == 1
    assert result["exponent_b"] == 1.5
    assert np.isnan(result["fit_rmse"])


@pytest.mark.parametrize(
    "times,values", [([[1, 2], [3, 4]], [1, 2, 3, 4]), ([1, 2], [1]), (["bad"], [2])]
)
def test_malformed_arrays_return_invalid_data_status(times, values):
    result = fitting.fit_growth_curve(times, values)
    assert result["fit_status"] == "invalid_data"
    assert np.isnan(result["exponent_b"])


def test_low_optimizer_budget_reports_nonconvergence():
    times = np.linspace(1.0, 100.0, 18)
    values = 5.0 + 0.3 * times**1.2375

    result = fitting.fit_growth_curve(
        times,
        values,
        config=fitting.GrowthFitConfig(
            max_nfev=1, initial_scaling=0.1, initial_offset=0.0
        ),
    )

    assert result["fit_status"] == "not_converged"
    assert np.isnan(result["exponent_b"])
    assert "evaluation" in result["fit_message"].lower()


def test_optimizer_failure_returns_explicit_status(monkeypatch):
    def fail_optimizer(*_args, **_kwargs):
        raise FloatingPointError("Synthetic numerical failure")

    monkeypatch.setattr(fitting, "least_squares", fail_optimizer)
    result = fitting.fit_growth_curve(np.arange(1.0, 10.0), np.arange(2.0, 11.0))
    assert result["fit_status"] == "numerical_failure"
    assert "Synthetic numerical failure" in result["fit_message"]


@pytest.mark.parametrize(
    "options",
    [
        {"fit_offset": 1},
        {"exponent_bounds": (0.0, 4.0)},
        {"exponent_bounds": (1.0, np.inf)},
        {"exponent_bounds": (2.0, 1.0)},
        {"scaling_bounds": (1.0, 1.0)},
        {"offset_bounds": (np.nan, 3.0)},
        {"initial_exponent": 5.0},
        {"initial_exponent": np.nan},
        {"initial_exponent": None},
        {"initial_scaling": -1.0},
        {"initial_offset": np.inf},
        {"initial_offset": 4.0, "offset_bounds": (0.0, 3.0)},
        {"max_nfev": 0},
        {"max_nfev": True},
        {"min_points": 0},
    ],
)
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        fitting.GrowthFitConfig(**options)


def test_configuration_is_immutable_and_accepts_explicit_starts():
    config = fitting.GrowthFitConfig(
        initial_exponent=2.0, initial_scaling=0.4, initial_offset=3.0
    )
    with pytest.raises(FrozenInstanceError):
        config.initial_exponent = 1.0
    times = np.linspace(1.0, 20.0, 15)
    result = fitting.fit_growth_curve(times, 3.0 + 0.4 * times**2, config=config)
    assert result["fit_status"] == "ok"
    assert result["exponent_b"] == pytest.approx(2.0)


def test_configuration_canonicalizes_mutable_bounds_and_numeric_starts():
    bounds = [0.0, 2.0]
    config = fitting.GrowthFitConfig(
        scaling_bounds=bounds, initial_exponent="1.5", initial_scaling="0.3"
    )
    bounds[1] = 0.1

    assert config.scaling_bounds == (0.0, 2.0)
    times = np.arange(1.0, 12.0)
    result = fitting.fit_growth_curve(times, 2.0 + 0.3 * times**1.5, config=config)
    assert result["fit_status"] == "ok"
    assert result["exponent_b"] == pytest.approx(1.5)


def test_free_exponent_recovers_growth_in_noisy_metrics():
    times = np.linspace(1.0, 100.0, 50)
    values = 4.0 + 0.25 * times**1.6
    values += np.random.default_rng(42).normal(0.0, 0.05, size=times.size)

    result = fitting.fit_growth_curve(times, values)

    assert result["fit_status"] == "ok", result["fit_message"]
    assert result["exponent_b"] == pytest.approx(1.6, abs=0.005)
    assert result["offset_c"] == pytest.approx(4.0, abs=0.05)
    assert 0.0 < result["fit_rmse"] < 0.1


def test_vanishing_growth_does_not_report_a_free_exponent():
    times = np.arange(1.0, 15.0)
    result = fitting.fit_growth_curve(times, 20.0 - times)

    assert result["fit_status"] == "not_identifiable", result["fit_message"]
    assert np.isnan(result["exponent_b"])


@pytest.mark.parametrize("exponent", [0.0, -1.0, np.nan, np.inf])
def test_invalid_fixed_exponent_is_rejected(exponent):
    with pytest.raises(ValueError, match="exponent"):
        fitting.fit_growth_curve([1, 2, 3, 4], [1, 2, 3, 4], exponent=exponent)


def test_prediction_includes_zero_and_avoids_intermediate_power_overflow():
    predicted = fitting.predict_growth(
        [0.0, 1e160], offset_c=2.0, scaling_a=1e-300, exponent_b=2.0
    )
    np.testing.assert_allclose(predicted, [2.0, 1e20])


@pytest.mark.parametrize("times", [[-1.0], [np.nan], [np.inf]])
def test_prediction_rejects_invalid_horizons(times):
    with pytest.raises(ValueError, match="times"):
        fitting.predict_growth(times, offset_c=1.0, scaling_a=1.0, exponent_b=1.0)
