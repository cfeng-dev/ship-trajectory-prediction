"""Scientific edge cases identified by the independent growth-analysis review."""

import numpy as np
import pandas as pd
import pytest

from bayestraj.validation import growth_analysis, growth_data


def test_growth_cohort_is_shared_across_horizons_as_well_as_models():
    tables = {}
    for method in ("smc", "vi"):
        values = np.array([1.0, 3.0, 999.0, 1.0, 3.0])
        table = pd.DataFrame(
            {
                "model": method,
                "inference_method": method,
                "configured_observation_count": 7 if method == "vi" else np.nan,
                "forecast_origin_seconds": [1.0, 2.0, 3.0, 1.0, 2.0],
                "horizon_steps": [1, 1, 1, 2, 2],
                "horizon_seconds": [2.0, 2.0, 2.0, 4.0, 4.0],
                "ADE": values,
                "FDE": values,
                "RMSE": values,
                "POSITION_RMSE": values,
                "SIGMA_POS": np.nan,
                "joint_coverage_50": 0.5,
                "joint_coverage_90": 0.9,
            }
        )
        tables[method] = table
    with pytest.warns(UserWarning, match="common origins"):
        data = growth_data._assemble(
            tables, {name: name + ".csv" for name in tables}, metadata=False
        )
    assert data.curves.n_origins.eq(2).all()
    np.testing.assert_allclose(data.curves.FDE, 2.0)
    assert set(data.origins.forecast_origin_seconds) == {1.0, 2.0}
    assert data.audit.omitted_origin_count.eq(1).all()


def _batch_data(starts, training_count):
    rows = []
    for origin in starts:
        for h in range(1, 5):
            value = 2.0 + 0.3 * h**1.5
            rows.append(
                dict(
                    model="Bayesian CTRV (VI, T=7)",
                    inference_method="vi",
                    configured_observation_count=training_count,
                    forecast_origin_seconds=origin,
                    horizon_steps=h,
                    horizon_seconds=float(h),
                    ADE=value,
                    FDE=value,
                    RMSE=value,
                    POSITION_RMSE=value,
                    SIGMA_POS=value,
                    joint_coverage_50=0.5,
                    joint_coverage_90=0.9,
                )
            )
    origins = pd.DataFrame(rows)
    return growth_data.GrowthDataset(
        growth_data.aggregate_origin_metrics(origins), origins, pd.DataFrame()
    )


def test_bootstrap_observes_long_training_gap_before_dense_future():
    data = _batch_data(np.r_[np.arange(7), np.arange(107, 180)], 7)
    with pytest.raises(ValueError, match="training overlap"):
        growth_analysis.fit_growth_analysis(
            data,
            metrics=("FDE",),
            horizon_ranges_seconds=((0, None),),
            bootstrap=growth_analysis.BootstrapConfig(
                replicates=2, block_length_origins=10
            ),
        )


def test_unavailable_training_history_does_not_generate_automatic_ci():
    data = _batch_data(np.arange(5), 7)
    fits = growth_analysis.fit_growth_analysis(
        data,
        metrics=("FDE",),
        horizon_ranges_seconds=((0, None),),
        bootstrap=growth_analysis.BootstrapConfig(replicates=2),
    )
    free = fits.query("fit_function == 'free_power'").iloc[0]
    assert free.bootstrap_status == "unavailable_training_overlap"
    assert np.isnan(free.exponent_ci_lower)
