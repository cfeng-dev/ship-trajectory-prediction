"""Saved growth curves keep real times, common origins and metric definitions."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from bayestraj.validation import growth_data


def compact_fixture(directory, method="smc", *, origins=(0, 1, 2, 3), covariance=True):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for origin in origins:
        errors = origin + np.arange(1, 5, dtype=float)
        for h in range(1, 5):
            row = dict(
                inference_method=method,
                configured_observation_count=7 if method in {"vi", "mcmc"} else np.nan,
                observation_count=7 if method in {"vi", "mcmc"} else origin + 2,
                window_index=origin,
                forecast_origin_seconds=100.0 + origin,
                horizon_steps=h,
                horizon_seconds=[1.0, 2.5, 4.0, 6.0][h - 1] + origin * 0.1,
                point_estimate="mean",
                ade_m=errors[:h].mean(),
                fde_m=errors[h - 1],
                rmse_m=np.sqrt(np.mean(errors[:h] ** 2)),
                energy_score_m=1.0,
                negative_log_predictive_density=2.0,
                joint_coverage_50=0.5,
                joint_coverage_90=0.9,
                fit_runtime_seconds=0.1,
                runtime_prediction_count=4,
            )
            if covariance:
                row.update(
                    position_cov_xx_m2=4.0 * h**2,
                    position_cov_xy_m2=0.0,
                    position_cov_yy_m2=5.0 * h**2,
                    position_sigma_m=3.0 * h,
                    uncertainty_source="posterior_predictive_samples",
                )
            records.append(row)
    path = directory / (
        "imm.csv"
        if method == "imm"
        else f"bayesian_ctrv_{method}"
        + ("_07.csv" if method in {"vi", "mcmc"} else ".csv")
    )
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def test_compact_growth_preserves_endpoint_and_prefix_statistics(tmp_path):
    compact_fixture(tmp_path)
    compact_fixture(tmp_path, "vi")
    data = growth_data.read_growth_data(tmp_path)
    curves = data.curves.query("model == 'Bayesian CTRV (SMC)'")
    np.testing.assert_allclose(curves.horizon_seconds, [1.15, 2.65, 4.15, 6.15])
    np.testing.assert_allclose(curves.FDE, [2.5, 3.5, 4.5, 5.5])
    np.testing.assert_allclose(curves.SIGMA_POS, [3, 6, 9, 12])
    endpoint_errors = np.arange(4) + 4
    assert curves.iloc[-1].POSITION_RMSE == pytest.approx(
        np.sqrt(np.mean(endpoint_errors**2))
    )
    assert curves.iloc[-1].RMSE < curves.iloc[-1].POSITION_RMSE
    assert data.origins.shape[0] == 32
    assert data.audit.cohort_status.eq("verified_shared_origins").all()
    assert set(data.curves.model) == {"Bayesian CTRV (SMC)", "Bayesian CTRV (VI, T=7)"}


def test_intersect_origins_before_aggregating_every_horizon(tmp_path):
    compact_fixture(tmp_path, origins=(0, 1, 2, 3))
    compact_fixture(tmp_path, "vi", origins=(1, 2, 3, 4))
    with pytest.warns(UserWarning, match="common origins"):
        data = growth_data.read_growth_data(tmp_path)
    assert set(data.origins.forecast_origin_seconds) == {101.0, 102.0, 103.0}
    assert data.curves.n_origins.eq(3).all()
    assert data.audit.omitted_origin_count.eq(1).all()


def test_missing_covariance_is_not_reconstructed_from_error(tmp_path):
    compact_fixture(tmp_path, covariance=False)
    data = growth_data.read_growth_data(tmp_path)
    assert data.curves.SIGMA_POS.isna().all()
    assert data.audit.uncertainty_status.eq("missing_uncertainty").all()


def test_invalid_covariance_cannot_create_a_sigma(tmp_path):
    path = compact_fixture(tmp_path)
    table = pd.read_csv(path)
    table.loc[0, "position_cov_xy_m2"] = 1e6
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="covariance|semidefinite"):
        growth_data.read_growth_data(tmp_path)


def test_aggregated_input_reports_unverifiable_cohort_and_no_origins(tmp_path):
    summary = pd.DataFrame(
        dict(
            model=["IMM"] * 4,
            inference_method=["imm"] * 4,
            prediction_count=[1, 2, 3, 4],
            mean_horizon_seconds=[2.0, 5.0, 8.0, 11.0],
            ade_m=[1.0, 2.0, 3.0, 4.0],
            fde_m=[2.0, 4.0, 6.0, 8.0],
            rmse_m=[1.5, 2.5, 3.5, 4.5],
        )
    )
    summary.to_csv(tmp_path / "forecast_steps_summary.csv", index=False)
    with pytest.warns(UserWarning, match="aggregated"):
        data = growth_data.read_growth_data(tmp_path)
    assert data.origins.empty
    assert data.curves.POSITION_RMSE.isna().all()
    assert data.audit.cohort_status.eq("not_verifiable_aggregated").all()
    np.testing.assert_allclose(data.curves.horizon_seconds, [2, 5, 8, 11])


def test_same_h_requires_matching_measured_horizon_times(tmp_path):
    compact_fixture(tmp_path)
    path = compact_fixture(tmp_path, "vi")
    table = pd.read_csv(path)
    table.horizon_seconds += 0.2
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="horizon_seconds"):
        growth_data.read_growth_data(tmp_path)


def test_mixed_uncertainty_sources_use_common_horizons_and_origins(
    tmp_path, monkeypatch
):
    primary_dir, fallback_dir = tmp_path / "primary", tmp_path / "fallback"
    compact_fixture(primary_dir)
    compact_fixture(primary_dir, "imm", covariance=False)
    compact_fixture(fallback_dir, "imm", origins=(1, 2, 3, 4))
    primary = growth_data.read_growth_data(primary_dir)
    fallback = growth_data.read_growth_data(fallback_dir)
    fallback = dataclasses.replace(
        fallback,
        curves=fallback.curves.query("horizon_steps <= 3"),
        origins=fallback.origins.query("horizon_steps <= 3"),
    )
    datasets = {primary_dir: primary, fallback_dir: fallback}
    monkeypatch.setattr(growth_data, "read_growth_data", lambda path: datasets[path])
    with pytest.warns(UserWarning, match="common"):
        result = growth_data.read_uncertainty_growth_data(
            primary_dir, fallback_dirs=(fallback_dir,)
        )
    assert result.curves.n_origins.eq(3).all()
    assert set(result.curves.horizon_steps) == {1, 2, 3}
    assert set(result.origins.forecast_origin_seconds) == {101.0, 102.0, 103.0}
    assert result.audit.cohort_status.eq("verified_shared_origins").all()


def test_uncertainty_fallback_rejects_unrelated_forecast_times(tmp_path, monkeypatch):
    primary_dir, fallback_dir = tmp_path / "primary", tmp_path / "fallback"
    compact_fixture(primary_dir, "imm", covariance=False)
    compact_fixture(fallback_dir, "imm", origins=(10, 11, 12, 13))
    datasets = {
        primary_dir: growth_data.read_growth_data(primary_dir),
        fallback_dir: growth_data.read_growth_data(fallback_dir),
    }
    monkeypatch.setattr(growth_data, "read_growth_data", lambda path: datasets[path])
    with pytest.warns(UserWarning, match="unmatched covariance"):
        data = growth_data.read_uncertainty_growth_data(
            primary_dir, fallback_dirs=(fallback_dir,)
        )
    assert data.curves.SIGMA_POS.isna().all()
    assert data.audit.uncertainty_status.eq("missing_uncertainty").all()


def test_complete_uncertainty_does_not_read_unnecessary_fallback(tmp_path, monkeypatch):
    compact_fixture(tmp_path)
    data = growth_data.read_growth_data(tmp_path)
    calls = []
    unused = tmp_path / "unused"
    unused.mkdir()

    def read(path):
        calls.append(path)
        assert path == tmp_path
        return data

    monkeypatch.setattr(growth_data, "read_growth_data", read)
    result = growth_data.read_uncertainty_growth_data(tmp_path, fallback_dirs=(unused,))
    assert len(calls) == 1
    assert np.isfinite(result.curves.SIGMA_POS).all()
