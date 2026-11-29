"""Tests for non-Rao-Blackwellized online CTRV particle filtering."""

import copy

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

import bayestraj.inference.ctrv_smc as smc
import bayestraj.models.bayesian_ctrv as ctrv_model


def _straight_proposal_filter(*, particle_count=8, speed=18.0):
    states = np.broadcast_to(
        np.array([0.0, 0.0, speed, 0.0, 0.0]), (particle_count, 5)
    ).copy()
    return smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=particle_count,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(
            np.broadcast_to(np.array([0.5, 1.0, 0.1]), (particle_count, 3)).copy()
        ),
        state_particles=states.copy(),
        weights=np.full(particle_count, 1.0 / particle_count),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=2,
        forecast_origin_particles=states.copy(),
    )


@pytest.mark.parametrize(
    "covariance", [None, np.zeros((2, 2)), np.array([[4.0, 1.0], [1.0, 2.0]])]
)
def test_guided_update_is_used_with_or_without_sensor_covariance(
    monkeypatch, covariance
):
    original = smc.SequentialMonteCarloCTRVFilter._observation_guided_proposal
    calls = []

    def record(self, *args, **kwargs):
        calls.append(kwargs.get("measurement_covariance"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        smc.SequentialMonteCarloCTRVFilter, "_observation_guided_proposal", record
    )
    online_filter = _straight_proposal_filter(particle_count=128)
    online_filter.update(1.0, 20.0, 0.0, measurement_covariance=covariance)
    assert len(calls) == 1
    if covariance is None:
        assert calls[0] is None
    else:
        np.testing.assert_array_equal(calls[0], covariance)
    assert np.isfinite(online_filter.weights).all()
    assert online_filter.weights.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("cross_covariance", (0.0, 1.0, -1.0))
def test_observation_guided_proposal_matches_correlated_gaussian_conditioning_and_density_correction(
    monkeypatch, cross_covariance
):
    online_filter = _straight_proposal_filter()
    covariance = np.array([[4.0, cross_covariance], [cross_covariance, 2.0]])
    captured = {}

    def sample(means, covariances, _generator):
        captured["means"] = means.copy()
        captured["covariances"] = covariances.copy()
        return means + np.array([0.3, 0.04])

    monkeypatch.setattr(smc, "_sample_two_dimensional_gaussians", sample)
    origins, parameters, base_log_weights, correction = (
        online_filter._observation_guided_proposal(
            1.0,
            20.0,
            0.0,
            np.ones(8),
            np.full(8, 0.1),
            measurement_covariance=covariance,
        )
    )
    # At straight motion, the position Jacobian is diag(1, 10); J Q J.T = I.
    sensor_covariance = covariance + 0.5**2 * np.eye(2)
    innovation_covariance = np.eye(2) + sensor_covariance
    inverse = np.linalg.inv(innovation_covariance)
    motion_scale = np.diag([1.0, 0.1])
    expected_mean = np.array([18.0, 0.0]) + motion_scale @ inverse @ np.array(
        [2.0, 0.0]
    )
    expected_covariance = motion_scale @ (np.eye(2) - inverse) @ motion_scale
    np.testing.assert_allclose(
        captured["means"], np.tile(expected_mean, (8, 1)), atol=1e-12
    )
    np.testing.assert_allclose(
        captured["covariances"], np.tile(expected_covariance, (8, 1, 1)), atol=1e-12
    )
    motion = origins[:, [2, 4]]
    reflected = motion.copy()
    reflected[:, 0] *= -1.0
    prior = np.logaddexp(
        norm.logpdf(motion[:, 0], 18.0, 1.0), norm.logpdf(-motion[:, 0], 18.0, 1.0)
    )
    prior += norm.logpdf(motion[:, 1], 0.0, 0.1)
    proposal = np.logaddexp(
        multivariate_normal.logpdf(motion, mean=expected_mean, cov=expected_covariance),
        multivariate_normal.logpdf(
            reflected, mean=expected_mean, cov=expected_covariance
        ),
    )
    ancestor_density = multivariate_normal.logpdf(
        [20.0, 0.0], mean=[18.0, 0.0], cov=innovation_covariance
    )
    np.testing.assert_allclose(
        correction, prior - proposal - ancestor_density, atol=1e-10
    )
    np.testing.assert_array_equal(base_log_weights, np.zeros(8))
    np.testing.assert_array_equal(parameters, online_filter.parameter_particles)


@pytest.mark.parametrize("speed", (18.0, 0.2))
def test_zero_sensor_covariance_matches_the_standard_guided_update(speed):
    standard = _straight_proposal_filter(particle_count=128, speed=speed)
    with_covariance = copy.deepcopy(standard)
    standard.update(1.0, speed + 0.2, 0.0)
    with_covariance.update(
        1.0, speed + 0.2, 0.0, measurement_covariance=np.zeros((2, 2))
    )
    np.testing.assert_allclose(
        with_covariance.forecast_origin_particles,
        standard.forecast_origin_particles,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        with_covariance.parameter_particles, standard.parameter_particles, atol=1e-12
    )
    np.testing.assert_allclose(with_covariance.weights, standard.weights, atol=1e-12)
    assert with_covariance.last_log_predictive_density == pytest.approx(
        standard.last_log_predictive_density
    )


@pytest.mark.parametrize(
    "speed, covariance",
    [(1.0, np.eye(2) * 25.0), (5.0, np.diag([100.0, 0.01]))],
)
def test_guided_noisy_sensor_preserves_previously_learned_heading(speed, covariance):
    online_filter = _straight_proposal_filter(particle_count=512, speed=speed)
    online_filter.processed_observation_count = 200
    online_filter.parameter_particles = np.log(np.tile([0.1, 0.01, 0.0001], (512, 1)))
    online_filter.update(1.0, speed, 0.0, measurement_covariance=covariance)
    origins = online_filter.forecast_origin_particles
    heading_alignment = np.abs(
        np.sum(online_filter.weights * np.exp(1j * origins[:, 3]))
    )
    assert heading_alignment > 0.9999
    assert np.sum(online_filter.weights[abs(origins[:, 3]) > np.pi / 2]) < 0.001
    assert np.sum(online_filter.weights * origins[:, 0]) == pytest.approx(
        speed, abs=0.05
    )


def test_smc_config_has_comparable_particle_filter_defaults():
    config = smc.SequentialMonteCarloCTRVConfig()

    assert config.particle_count == 4_000
    assert config.posterior_draw_count == 1_000
    assert config.resample_ess_fraction == 0.5
    assert config.rejuvenation_scale == 0.05
    assert "predictive_log_density_threshold" not in config.__dataclass_fields__
    assert "br24_recovery_nis_gate" not in config.__dataclass_fields__


def test_smc_predictive_log_density_matches_weighted_gaussian_mixture():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(
            np.array(
                [
                    [1.0, 1e-12, 1e-12],
                    [2.0, 1e-12, 1e-12],
                ]
            )
        ),
        state_particles=np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        weights=np.array([0.25, 0.75]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 0.0, 0.0)

    log_components = np.array(
        [
            -np.log(2.0 * np.pi) - 2.0 * np.log(1.0),
            -np.log(2.0 * np.pi) - 2.0 * np.log(2.0) - 0.5 * 4.0,
        ]
    )
    expected = np.log(np.sum(np.array([0.25, 0.75]) * np.exp(log_components)))
    assert online_filter.last_log_predictive_density == pytest.approx(expected)


def test_smc_predictive_log_density_uses_logsumexp_for_distant_observations():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(np.full((2, 3), [1.0, 1e-12, 1e-12])),
        state_particles=np.zeros((2, 5)),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 1_000_000.0, -1_000_000.0)

    assert np.isfinite(online_filter.last_log_predictive_density)
    assert online_filter.last_log_predictive_density < -1e11


def test_smc_predictive_log_density_distinguishes_supported_and_lost_positions():
    def make_filter():
        return smc.SequentialMonteCarloCTRVFilter(
            config=smc.SequentialMonteCarloCTRVConfig(
                particle_count=2,
                posterior_draw_count=2,
                resample_ess_fraction=0.01,
            ),
            parameter_particles=np.log(np.full((2, 3), [1.0, 1e-12, 1e-12])),
            state_particles=np.zeros((2, 5)),
            weights=np.array([0.5, 0.5]),
            generator=np.random.default_rng(42),
            last_observation_time_seconds=0.0,
            processed_observation_count=1,
        )

    supported = make_filter()
    lost = make_filter()
    supported.update(1.0, 0.0, 0.0)
    lost.update(1.0, 100.0, 100.0)

    assert supported.last_log_predictive_density > lost.last_log_predictive_density


def test_smc_records_a_low_predictive_density_without_track_recovery():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(np.full((2, 3), [1.0, 1e-12, 1e-12])),
        state_particles=np.zeros((2, 5)),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 100.0, 100.0)

    assert online_filter.last_log_predictive_density < -3.0
    assert not hasattr(online_filter, "track_lost")
    assert not hasattr(online_filter, "reinitialization_count")


def test_smc_keeps_filtering_after_a_very_low_predictive_density():
    particle_count = 64
    parameter_particles = np.log(
        np.broadcast_to(
            np.array([1.0, 1e-12, 1e-12]),
            (particle_count, 3),
        ).copy()
    )
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=16,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=parameter_particles.copy(),
        state_particles=np.broadcast_to(
            np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
            (particle_count, 5),
        ).copy(),
        weights=np.linspace(1.0, particle_count, particle_count)
        / np.sum(np.arange(1.0, particle_count + 1.0)),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 100.0, 0.0)

    assert online_filter.last_log_predictive_density < -3.0
    assert online_filter.parameter_particles == pytest.approx(parameter_particles)


def test_smc_keeps_the_regular_update_when_predictive_density_is_supported():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(np.full((2, 3), [1.0, 1e-12, 1e-12])),
        state_particles=np.zeros((2, 5)),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 0.0, 0.0)

    assert not hasattr(online_filter, "track_lost")
    assert not hasattr(online_filter, "reinitialization_count")


def test_smc_predictive_log_density_is_recorded_before_observation_guided_proposal(
    monkeypatch,
):
    particle_count = 4
    state_particles = np.broadcast_to(
        np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
        (particle_count, 5),
    ).copy()

    def make_filter():
        return smc.SequentialMonteCarloCTRVFilter(
            config=smc.SequentialMonteCarloCTRVConfig(
                particle_count=particle_count,
                posterior_draw_count=2,
                resample_ess_fraction=0.01,
            ),
            parameter_particles=np.log(
                np.broadcast_to(
                    np.array([1.0, 1e-12, 1e-12]),
                    (particle_count, 3),
                ).copy()
            ),
            state_particles=state_particles.copy(),
            weights=np.full(particle_count, 1.0 / particle_count),
            generator=np.random.default_rng(42),
            last_observation_time_seconds=0.0,
            processed_observation_count=2,
            forecast_origin_particles=state_particles.copy(),
        )

    baseline = make_filter()
    baseline.update(1.0, 1.0, 2.0)

    def distorted_observation_guided_proposal(
        self, dt, x_observed, y_observed, *_scales, **_options
    ):
        proposed_origins = np.full_like(self.state_particles, 100.0)
        return (
            proposed_origins,
            self.parameter_particles.copy(),
            np.log(self.weights),
            np.zeros(self.config.particle_count),
        )

    monkeypatch.setattr(
        smc.SequentialMonteCarloCTRVFilter,
        "_observation_guided_proposal",
        distorted_observation_guided_proposal,
    )
    modified = make_filter()
    modified.update(1.0, 1.0, 2.0)

    assert modified.last_log_predictive_density == pytest.approx(
        baseline.last_log_predictive_density
    )


def test_smc_predictive_log_density_history_does_not_change_filter_state():
    first_config = smc.SequentialMonteCarloCTRVConfig(
        particle_count=64,
        posterior_draw_count=16,
    )
    second_config = smc.SequentialMonteCarloCTRVConfig(
        particle_count=64,
        posterior_draw_count=16,
    )
    time_seconds = np.array([0.0, 1.0, 2.0])
    x_observed = np.array([0.0, 1.0, 2.0])
    y_observed = np.zeros(3)
    first_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        time_seconds,
        x_observed,
        y_observed,
        priors=ctrv_model.BayesianCTRVPriors(),
        config=first_config,
        seed=42,
    )
    second_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        time_seconds,
        x_observed,
        y_observed,
        priors=ctrv_model.BayesianCTRVPriors(),
        config=second_config,
        seed=42,
    )

    assert len(first_filter.predictive_log_density_history) == 2
    assert not hasattr(first_filter, "track_lost")
    assert not hasattr(second_filter, "track_lost")
    assert second_filter.state_particles == pytest.approx(first_filter.state_particles)
    assert second_filter.parameter_particles == pytest.approx(
        first_filter.parameter_particles
    )
    assert second_filter.weights == pytest.approx(first_filter.weights)


def _noiseless_turning_trajectory():
    """Return a deterministic CTRV-compatible route for forecast regression tests."""
    time_seconds = np.arange(671, dtype=float)
    speed_mps = 3.0
    turn_rate_rad_s = np.deg2rad(1.5)
    turn_radius_m = speed_mps / turn_rate_rad_s
    x_observed = turn_radius_m * np.sin(turn_rate_rad_s * time_seconds)
    y_observed = turn_radius_m * (1.0 - np.cos(turn_rate_rad_s * time_seconds))
    return time_seconds, x_observed, y_observed


def test_smc_preserves_forecast_spread_for_a_noiseless_turning_route():
    """A deterministic turn must retain position spread without external data."""
    time_seconds, x_observed, y_observed = _noiseless_turning_trajectory()

    priors = ctrv_model.BayesianCTRVPriors()
    assert not hasattr(priors, "sigma_position_observation_floor_m")
    online_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        time_seconds[:669],
        x_observed[:669],
        y_observed[:669],
        priors=priors,
        config=smc.SequentialMonteCarloCTRVConfig(),
        seed=42,
    )
    forecast = online_filter.forecast(time_seconds[669:671], seed=1_000_042)
    first_prediction = np.array(
        [
            np.median(forecast.stan_variable("x_prediction")[:, 0]),
            np.median(forecast.stan_variable("y_prediction")[:, 0]),
        ]
    )
    first_reference = np.array([x_observed[669], y_observed[669]])
    spread = np.array(
        [
            np.std(forecast.stan_variable("x_prediction")[:, 0]),
            np.std(forecast.stan_variable("y_prediction")[:, 0]),
        ]
    )

    assert np.all(np.isfinite(spread))
    assert np.min(spread) > 0.0
    assert np.linalg.norm(first_prediction - first_reference) < 5.0


def test_smc_initializes_weighted_full_state_and_parameter_particles():
    particle_count = 64

    online_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        np.array([0.0]),
        np.array([12.0]),
        np.array([-4.0]),
        priors=ctrv_model.BayesianCTRVPriors(),
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=16,
        ),
        seed=42,
    )

    assert online_filter.state_particles.shape == (particle_count, 5)
    assert online_filter.parameter_particles.shape == (particle_count, 3)
    assert online_filter.weights.shape == (particle_count,)
    assert not hasattr(online_filter, "state_covariances")
    assert np.all(np.isfinite(online_filter.state_particles))
    assert np.all(np.isfinite(online_filter.parameter_particles))
    assert np.all(np.exp(online_filter.parameter_particles) > 0.0)
    assert np.sum(online_filter.weights) == np.float64(1.0)
    assert online_filter.effective_sample_size == particle_count
    assert online_filter.processed_observation_count == 1


def test_smc_update_propagates_full_states_and_weights_the_observation():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(
            np.array(
                [
                    [1.0, 1e-12, 1e-12],
                    [1.0, 1e-12, 1e-12],
                ]
            )
        ),
        state_particles=np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 10.0, 1.0, 0.0, 0.0],
            ]
        ),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 1.0, 0.0)

    assert online_filter.state_particles[:, 0] == pytest.approx([1.0, 1.0])
    assert online_filter.state_particles[:, 1] == pytest.approx([0.0, 10.0])
    assert online_filter.weights[0] > 0.999
    assert np.sum(online_filter.weights) == pytest.approx(1.0)
    assert online_filter.last_effective_sample_size == pytest.approx(1.0)
    assert online_filter.processed_observation_count == 2
    assert online_filter.last_observation_time_seconds == 1.0


def test_smc_update_propagates_current_motion_before_evolving_next_motion():
    initial_states = np.array(
        [
            [0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0, 0.0],
        ]
    )
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(
            np.broadcast_to(np.array([100.0, 5.0, 1e-12]), (2, 3)).copy()
        ),
        state_particles=initial_states.copy(),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 3.0, 0.0)

    assert online_filter.forecast_origin_particles[:, 0] == pytest.approx([2.0, 4.0])
    assert online_filter.forecast_origin_particles[:, 2] == pytest.approx([2.0, 4.0])
    assert online_filter.state_particles[:, 0] == pytest.approx([2.0, 4.0])
    assert not np.allclose(online_filter.state_particles[:, 2], [2.0, 4.0])


@pytest.mark.parametrize(
    "measurement_covariance", [None, np.array([[0.01, 0.003], [0.003, 0.02]])]
)
def test_smc_guided_update_recovers_turn_after_particle_collapse(
    measurement_covariance,
):
    particle_count = 512
    straight_state = np.array([0.0, 0.0, 2.0, 0.0, 0.0])
    state_particles = np.broadcast_to(
        straight_state,
        (particle_count, 5),
    ).copy()
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=particle_count,
        ),
        parameter_particles=np.log(
            np.broadcast_to(
                np.array([0.05, 0.5, 1.0]),
                (particle_count, 3),
            ).copy()
        ),
        state_particles=state_particles.copy(),
        weights=np.full(particle_count, 1.0 / particle_count),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=1.0,
        processed_observation_count=2,
        forecast_origin_particles=state_particles.copy(),
    )

    online_filter.update(
        2.0,
        2.0 * np.sin(1.0),
        2.0 * (1.0 - np.cos(1.0)),
        measurement_covariance=measurement_covariance,
    )

    origins = online_filter.forecast_origin_particles
    assert origins is not None
    assert np.median(origins[:, 0]) == pytest.approx(2.0 * np.sin(1.0), abs=0.1)
    assert np.median(origins[:, 1]) == pytest.approx(
        2.0 * (1.0 - np.cos(1.0)),
        abs=0.1,
    )
    assert np.median(origins[:, 3]) == pytest.approx(1.0, abs=0.1)
    assert np.median(origins[:, 4]) == pytest.approx(1.0, abs=0.1)
    assert online_filter.last_effective_sample_size > 0.25 * particle_count


def test_smc_rejuvenates_unobservable_heading_before_vessel_restarts():
    particle_count = 1_024
    stopped_state = np.zeros(5)
    state_particles = np.broadcast_to(
        stopped_state,
        (particle_count, 5),
    ).copy()
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=particle_count,
        ),
        parameter_particles=np.log(
            np.broadcast_to(
                np.array([0.05, 1.0, 0.5]),
                (particle_count, 3),
            ).copy()
        ),
        state_particles=state_particles.copy(),
        weights=np.full(particle_count, 1.0 / particle_count),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=1.0,
        processed_observation_count=2,
        forecast_origin_particles=state_particles.copy(),
    )

    online_filter.update(2.0, 2.0 * np.cos(1.0), 2.0 * np.sin(1.0))

    origins = online_filter.forecast_origin_particles
    assert origins is not None
    assert np.median(origins[:, 2]) == pytest.approx(2.0, abs=0.15)
    assert np.median(origins[:, 3]) == pytest.approx(1.0, abs=0.15)
    assert np.median(origins[:, 4]) == pytest.approx(0.0, abs=0.15)


def test_smc_forecast_evolves_motion_after_the_completed_interval():
    particle_count = 64
    origin_state = np.array([0.0, 0.0, 2.0, 0.0, 0.0])
    origin_particles = np.broadcast_to(origin_state, (particle_count, 5)).copy()
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=particle_count,
            posterior_draw_count=particle_count,
        ),
        parameter_particles=np.log(
            np.broadcast_to(
                np.array([1.0, 2.0, 1e-12]),
                (particle_count, 3),
            ).copy()
        ),
        state_particles=origin_particles.copy(),
        weights=np.full(particle_count, 1.0 / particle_count),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
        forecast_origin_particles=origin_particles,
    )

    fit = online_filter.forecast(np.array([1.0, 2.0]), seed=43)
    x_prediction = fit.stan_variable("x_prediction")

    assert fit.stan_variable("speed_at_origin") == pytest.approx(
        np.full(particle_count, 2.0)
    )
    assert x_prediction[:, 0] == pytest.approx(np.full(particle_count, 2.0))
    assert np.std(x_prediction[:, 1]) > 0.0


def test_smc_observation_updates_parameter_particle_weights():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(
            np.array(
                [
                    [1.0, 1e-12, 1e-12],
                    [10.0, 1e-12, 1e-12],
                ]
            )
        ),
        state_particles=np.zeros((2, 5)),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 5.0, 0.0)

    assert online_filter.weights[1] > 0.999


def test_smc_update_uses_a_supplied_cartesian_measurement_covariance():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
            resample_ess_fraction=0.01,
        ),
        parameter_particles=np.log(np.full((2, 3), [1e-12, 1e-12, 1e-12])),
        state_particles=np.array(
            [[0.0, 0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0, 0.0]]
        ),
        weights=np.array([0.5, 0.5]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(
        1.0,
        0.0,
        0.0,
        measurement_covariance=np.eye(2) * 9.0,
    )

    expected_first_weight = 1.0 / (1.0 + np.exp(-0.5 * 16.0 / 9.0))
    assert online_filter.weights == pytest.approx(
        [expected_first_weight, 1.0 - expected_first_weight]
    )


def test_smc_advances_without_measurement_and_exposes_the_predicted_position():
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=2,
            posterior_draw_count=2,
        ),
        parameter_particles=np.log(np.full((2, 3), [1e-12, 1e-12, 1e-12])),
        state_particles=np.array(
            [[0.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0, 0.0]]
        ),
        weights=np.array([0.25, 0.75]),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    predicted_position, predicted_covariance = (
        online_filter.predict_position_distribution(1.0)
    )
    online_filter.advance_without_measurement(1.0)

    assert predicted_position == pytest.approx([2.0, 0.0])
    assert predicted_covariance == pytest.approx(np.zeros((2, 2)))
    assert online_filter.last_observation_time_seconds == 1.0
    np.testing.assert_allclose(
        online_filter.forecast_origin_particles[:, :2],
        [[2.0, 0.0], [2.0, 0.0]],
    )
    assert online_filter.weights == pytest.approx([0.25, 0.75])


def test_smc_initialization_processes_every_supplied_observation_once():
    online_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        np.arange(5, dtype=float),
        np.arange(5, dtype=float),
        np.zeros(5),
        priors=ctrv_model.BayesianCTRVPriors(),
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=128,
            posterior_draw_count=16,
        ),
        seed=42,
    )

    assert online_filter.processed_observation_count == 5
    assert online_filter.last_observation_time_seconds == 4.0
    assert online_filter.last_effective_sample_size is not None
    assert np.sum(online_filter.weights) == pytest.approx(1.0)


def test_smc_resamples_state_and_parameter_ancestry_together():
    expected_parameters = np.log(np.array([0.1, 1e-12, 1e-12]))
    online_filter = smc.SequentialMonteCarloCTRVFilter(
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=4,
            posterior_draw_count=2,
            resample_ess_fraction=1.0,
            rejuvenation_scale=0.0,
        ),
        parameter_particles=np.array(
            [
                expected_parameters,
                np.log(np.array([0.1, 2e-12, 1e-12])),
                np.log(np.array([0.1, 3e-12, 1e-12])),
                np.log(np.array([0.1, 4e-12, 1e-12])),
            ]
        ),
        state_particles=np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 10.0, 1.0, 0.0, 0.0],
                [0.0, 20.0, 1.0, 0.0, 0.0],
                [0.0, 30.0, 1.0, 0.0, 0.0],
            ]
        ),
        weights=np.full(4, 0.25),
        generator=np.random.default_rng(42),
        last_observation_time_seconds=0.0,
        processed_observation_count=1,
    )

    online_filter.update(1.0, 1.0, 0.0)

    assert online_filter.resample_count == 1
    assert online_filter.last_effective_sample_size == pytest.approx(1.0)
    assert online_filter.weights == pytest.approx(np.full(4, 0.25))
    assert online_filter.state_particles[:, 1] == pytest.approx(np.zeros(4))
    assert online_filter.parameter_particles == pytest.approx(
        np.broadcast_to(expected_parameters, (4, 3))
    )


def test_smc_samples_reproducible_current_posterior_without_advancing():
    online_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        np.arange(5, dtype=float),
        np.arange(5, dtype=float),
        np.zeros(5),
        priors=ctrv_model.BayesianCTRVPriors(),
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=128,
            posterior_draw_count=16,
        ),
        seed=42,
    )
    states_before = online_filter.state_particles.copy()
    parameters_before = online_filter.parameter_particles.copy()
    weights_before = online_filter.weights.copy()
    generator_state_before = copy.deepcopy(online_filter.generator.bit_generator.state)
    observation_count_before = online_filter.processed_observation_count

    first_fit = online_filter.sample_current_posterior(seed=43)
    second_fit = online_filter.sample_current_posterior(seed=43)

    for variable_name in ctrv_model.PARAMETER_NAMES:
        first_samples = first_fit.stan_variable(variable_name)
        second_samples = second_fit.stan_variable(variable_name)
        assert first_samples.shape == (16,)
        assert np.array_equal(first_samples, second_samples)
    assert online_filter.state_particles == pytest.approx(states_before)
    assert online_filter.parameter_particles == pytest.approx(parameters_before)
    assert online_filter.weights == pytest.approx(weights_before)
    assert online_filter.generator.bit_generator.state == generator_state_before
    assert online_filter.processed_observation_count == observation_count_before


def test_smc_forecast_exposes_shared_latent_and_observation_draws():
    online_filter = smc.SequentialMonteCarloCTRVFilter.initialize(
        np.arange(5, dtype=float),
        np.arange(5, dtype=float),
        np.zeros(5),
        priors=ctrv_model.BayesianCTRVPriors(),
        config=smc.SequentialMonteCarloCTRVConfig(
            particle_count=128,
            posterior_draw_count=16,
        ),
        seed=42,
    )
    states_before = online_filter.state_particles.copy()
    observation_count_before = online_filter.processed_observation_count

    fit = online_filter.forecast(np.arange(5, 8, dtype=float), seed=43)

    for variable_name in ctrv_model.PARAMETER_NAMES:
        samples = fit.stan_variable(variable_name)
        assert samples.shape == (16,)
        assert np.all(np.isfinite(samples))
    for variable_name in (
        "x_prediction",
        "y_prediction",
        "x_observation_prediction",
        "y_observation_prediction",
    ):
        samples = fit.stan_variable(variable_name)
        assert samples.shape == (16, 3)
        assert np.all(np.isfinite(samples))
    assert not np.array_equal(
        fit.stan_variable("x_prediction"),
        fit.stan_variable("x_observation_prediction"),
    )
    assert online_filter.state_particles == pytest.approx(states_before)
    assert online_filter.processed_observation_count == observation_count_before
