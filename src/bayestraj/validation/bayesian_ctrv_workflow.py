"""Rolling evaluation workflow for the parametric Bayesian CTRV model."""

import dataclasses
import time

import numpy as np
import pandas as pd

import bayestraj.forecasting.bayesian_ctrv as forecasting
import bayestraj.inference.br24_radar_tracker as br24_radar_tracker
import bayestraj.inference.cmdstan as cmdstan_inference
import bayestraj.inference.configuration as inference
import bayestraj.inference.ctrv_cmdstan as batch_inference
import bayestraj.inference.ctrv_smc as smc_model
import bayestraj.models.bayesian_ctrv as bayesian_model
import bayestraj.numeric_validation as numeric_validation
import bayestraj.observations.br24 as br24_observations
import bayestraj.observations.io as observations_io
import bayestraj.observations.window as observation_window
import bayestraj.validation.cli as validation_cli
import bayestraj.validation.metrics as metrics
import bayestraj.validation.position_uncertainty as position_uncertainty
import bayestraj.validation.reporting as reporting
import bayestraj.validation.rolling as rolling_validation

VI_EXECUTION_RETRIES = 2
EVALUATION_START_OBSERVATION_COUNT = 2


def _resolve_inference_configs(
    vi_config,
    mcmc_config,
    smc_config,
):
    """Return explicit inference settings or the source-owned defaults."""
    return (
        inference.create_default_vi_config() if vi_config is None else vi_config,
        inference.create_default_mcmc_config() if mcmc_config is None else mcmc_config,
        inference.create_default_ctrv_smc_config()
        if smc_config is None
        else smc_config,
    )


def run_bayesian_ctrv_evaluation(
    *,
    data_file,
    experiment: forecasting.RollingExperimentConfig,
    priors: bayesian_model.BayesianCTRVPriors,
    vi_config=None,
    mcmc_config=None,
    smc_config=None,
    fullrank_grad_samples,
    credible_interval,
    options: validation_cli.BayesianCTRVEvaluationOptions,
    selected_window_indices=None,
    association_records=None,
    on_forecast=None,
    retain_predictions=True,
    complete_forecasts_only=False,
    include_position_covariance: bool = False,
):
    """Evaluate forecasts and optionally collect consumed BR24 association rows.

    association_records receives raw fixes and explicit misses without changing
    the two-value return contract or processing additional radar cycles.
    on_forecast receives each scored window immediately. Streaming callers can
    disable retention; the return value is then an empty table and no summary.
    include_position_covariance adds covariance of paired latent forecast draws
    to each scored table before streaming, without changing the scoring metrics.
    """
    if not retain_predictions and on_forecast is None:
        raise ValueError("Streaming evaluation requires on_forecast.")
    vi_config, mcmc_config, smc_config = _resolve_inference_configs(
        vi_config,
        mcmc_config,
        smc_config,
    )
    configured_experiment = dataclasses.replace(
        experiment,
        observation_count=options.observation_count,
        prediction_count=options.prediction_count,
        stride=options.stride,
        inference_method=options.inference_method,
        inference_seed=options.inference_seed,
        position_noise_std_m=options.position_noise_std_m,
        position_noise_seed=options.position_noise_seed,
    )
    configured_priors = dataclasses.replace(
        priors,
        turn_rate_prior_abs_rate_deg_s=options.turn_rate_prior_abs_rate_deg_s,
    )
    if br24_observations.is_br24_tracking_input(data_file):
        _, radar_vi_config = inference.select_inference_config(
            "batch",
            "vi",
            vi_algorithm=options.vi_algorithm,
            require_converged=options.require_converged,
            vi_config=vi_config,
            mcmc_config=mcmc_config,
            fullrank_grad_samples=fullrank_grad_samples,
        )
        return _run_br24_radar_evaluation(
            data_file=data_file,
            experiment=configured_experiment,
            priors=configured_priors,
            vi_config=radar_vi_config,
            mcmc_config=mcmc_config,
            smc_config=smc_config,
            credible_interval=credible_interval,
            student_t_scores=options.student_t_scores,
            max_windows=options.max_windows,
            selected_window_indices=selected_window_indices,
            association_records=association_records,
            on_forecast=on_forecast,
            retain_predictions=retain_predictions,
            complete_forecasts_only=complete_forecasts_only,
            include_position_covariance=include_position_covariance,
        )
    return _run_evaluation(
        data_file=data_file,
        experiment=configured_experiment,
        priors=configured_priors,
        vi_config=vi_config,
        mcmc_config=mcmc_config,
        smc_config=smc_config,
        fullrank_grad_samples=fullrank_grad_samples,
        credible_interval=credible_interval,
        student_t_scores=options.student_t_scores,
        vi_algorithm=options.vi_algorithm,
        require_converged=options.require_converged,
        max_windows=options.max_windows,
        selected_window_indices=selected_window_indices,
        on_forecast=on_forecast,
        retain_predictions=retain_predictions,
        complete_forecasts_only=complete_forecasts_only,
        include_position_covariance=include_position_covariance,
    )


def _run_evaluation(
    *,
    data_file,
    experiment,
    priors,
    vi_config,
    mcmc_config,
    smc_config,
    fullrank_grad_samples,
    credible_interval,
    student_t_scores,
    vi_algorithm,
    require_converged,
    max_windows,
    selected_window_indices,
    on_forecast=None,
    retain_predictions=True,
    complete_forecasts_only=False,
    include_position_covariance: bool = False,
):
    """Run one configured rolling evaluation."""
    inference_mode, inference_method, window_mode = (
        inference.normalize_ctrv_rolling_inference_method(experiment.inference_method)
    )
    online_mode = inference_mode == "online"
    if online_mode:
        inference_config = {}
        if not isinstance(smc_config, smc_model.SequentialMonteCarloCTRVConfig):
            raise TypeError(
                "smc_config must be a SequentialMonteCarloCTRVConfig instance."
            )
    else:
        inference_method, inference_config = inference.select_inference_config(
            inference_mode,
            inference_method,
            vi_algorithm=vi_algorithm,
            require_converged=require_converged,
            vi_config=vi_config,
            mcmc_config=mcmc_config,
            fullrank_grad_samples=fullrank_grad_samples,
        )
    trajectory_data = _load_evaluation_trajectory(data_file)
    if trajectory_data.empty:
        raise ValueError("No trajectory rows found in the configured input file.")

    windows = _build_evaluation_windows(
        len(trajectory_data),
        online_mode=online_mode,
        batch_observation_count=experiment.observation_count,
        prediction_count=experiment.prediction_count,
        stride=experiment.stride,
        window_mode=window_mode,
    )
    if complete_forecasts_only:
        windows = [
            w for w in windows if w.prediction_count == experiment.prediction_count
        ]
        if not windows:
            raise ValueError(
                "No complete forecasts remain for the maximum prediction count."
            )
    windows = _select_window_specs(windows, selected_window_indices)
    if max_windows is not None:
        if isinstance(max_windows, bool) or max_windows < 1:
            raise ValueError("max_windows must be a positive integer or None.")
        windows = windows[:max_windows]

    route_x, route_y = _prepare_route_coordinates(trajectory_data)
    reference_data = trajectory_data.copy()
    reference_data["x"], reference_data["y"] = route_x, route_y
    route_covariances = observations_io.position_measurement_covariances(
        trajectory_data
    )
    reference_source = (
        "ground_truth" if "ground_truth_x" in trajectory_data else "observations"
    )
    route_time_seconds = _prepare_route_time_seconds(trajectory_data)
    route_noise_x, route_noise_y = _simulate_route_position_noise(
        len(trajectory_data),
        position_noise_std_m=experiment.position_noise_std_m,
        seed=experiment.position_noise_seed,
    )
    effective_stride = (
        experiment.prediction_count if experiment.stride is None else experiment.stride
    )
    print("=" * 72)
    print("Parametric Bayesian CTRV Rolling Evaluation")
    print("=" * 72)
    print(f"Data file             : {data_file}")
    print("Trajectory schema     : local time,x,y")
    print(f"Evaluation reference  : {reference_source}")
    print("Model                 : Bayesian CTRV")
    print(f"Inference mode        : {inference_mode.upper()}")
    print(f"Inference method      : {inference_method.upper()}")
    print(f"Evaluation starts at N: {EVALUATION_START_OBSERVATION_COUNT}")
    if not online_mode:
        print(f"Window mode           : {window_mode.upper()}")
        print(f"Maximum batch window  : {experiment.observation_count}")
    print(f"Prediction horizon    : {experiment.prediction_count}")
    print(f"Stride                : {effective_stride}")
    print(f"Forecast origins      : {len(windows)}")
    print("Position transition   : conditional CTRV; no Cartesian process noise")
    noise_description = (
        f"{experiment.position_noise_std_m:g} m (seed={experiment.position_noise_seed})"
        if experiment.position_noise_std_m > 0
        else "disabled"
    )
    print(f"Position noise        : {noise_description}")
    print(
        "Speed prior           : Half-Normal; P(speed > "
        f"{priors.speed_prior_upper_mps:g} m/s)="
        f"{priors.speed_prior_tail_probability:g}"
    )
    print(
        "Turn-rate prior       : Normal(0, scale); P(|turn rate| > "
        f"{priors.turn_rate_prior_abs_rate_deg_s:g} deg/s)="
        f"{priors.turn_rate_prior_tail_probability:g}"
    )
    print(
        "Observation-noise prior: Exponential("
        f"rate={priors.sigma_position_observation_prior_rate:.4f} 1/m; "
        "P(sigma > "
        f"{priors.sigma_position_observation_prior_upper_m:g} m)="
        f"{priors.sigma_position_observation_prior_tail_probability:g})"
    )
    print("Prior status          : ship-independent domain assumptions")
    print(
        "Process reference interval: "
        f"{bayesian_model.PROCESS_REFERENCE_INTERVAL_SECONDS:g} s"
    )
    print(
        "Speed-process prior   : Exponential("
        f"rate={priors.sigma_speed_process_prior_rate:.4f} s/m; "
        "P(sigma_speed > "
        f"{priors.sigma_speed_process_prior_upper_mps:g} m/s)="
        f"{priors.sigma_speed_process_prior_tail_probability:g})"
    )
    print(
        "Turn-process prior    : Exponential("
        f"rate={priors.sigma_turn_rate_process_prior_rate:.4f} s/rad; "
        "P(sigma_turn > "
        f"{priors.sigma_turn_rate_process_prior_upper_deg_s:g} deg/s)="
        f"{priors.sigma_turn_rate_process_prior_tail_probability:g})"
    )
    if online_mode:
        _print_smc_configuration(smc_config)

    prediction_tables = []
    online_filter = None
    noisy_route_x = trajectory_data["x"].to_numpy(dtype=float) + route_noise_x
    noisy_route_y = trajectory_data["y"].to_numpy(dtype=float) + route_noise_y
    if online_mode and windows:
        online_filter = smc_model.SequentialMonteCarloCTRVFilter.initialize(
            route_time_seconds[:1],
            noisy_route_x[:1],
            noisy_route_y[:1],
            priors=priors,
            config=smc_config,
            seed=experiment.inference_seed,
            **(
                {"initial_measurement_covariance": route_covariances[0]}
                if route_covariances is not None
                else {}
            ),
        )
    for number, specification in enumerate(windows, start=1):
        window_seed = experiment.inference_seed
        print(
            f"\n{'Forecast' if online_mode else 'Window'} {number}/{len(windows)}: "
            f"observations={specification.observation_count}, "
            f"predictions={specification.prediction_count}, seed={window_seed}"
        )
        window = _prepare_evaluation_window(
            trajectory_data,
            observation_count=specification.observation_count,
            prediction_count=specification.prediction_count,
            start_index=specification.start_index,
        )
        position_observations = _build_window_position_observations(
            window,
            route_start_index=specification.start_index,
            route_noise_x=route_noise_x,
            route_noise_y=route_noise_y,
            position_noise_std_m=experiment.position_noise_std_m,
            noise_seed=experiment.position_noise_seed,
            route_covariances=route_covariances,
        )
        fit_runtime_started = time.perf_counter()
        is_prior_predictive = (
            not online_mode
            and specification.observation_count < bayesian_model.MIN_OBSERVATION_COUNT
        )
        if is_prior_predictive:
            draw_count = inference_config.get(
                "draws",
                inference_config.get("chains", 1)
                * inference_config.get("iter_sampling", 1_000),
            )
            fit = batch_inference.forecast_ctrv_prior_predictive(
                x_at_origin=position_observations.x_meters[-1],
                y_at_origin=position_observations.y_meters[-1],
                origin_time_seconds=window.time_seconds[window.observation_count - 1],
                future_time_seconds=window.time_seconds[window.prediction_slice],
                priors=priors,
                draw_count=draw_count,
                seed=experiment.inference_seed,
            )
        elif online_mode:
            online_filter = _advance_online_filter(
                online_filter,
                specification=specification,
                route_time_seconds=route_time_seconds,
                noisy_route_x=noisy_route_x,
                noisy_route_y=noisy_route_y,
                priors=priors,
                smc_config=smc_config,
                inference_seed=experiment.inference_seed,
                route_covariances=route_covariances,
            )
            prediction_stop_index = (
                specification.forecast_start_index + specification.prediction_count
            )
            fit = online_filter.forecast(
                route_time_seconds[
                    specification.forecast_start_index : prediction_stop_index
                ],
                seed=1_000_000 + window_seed,
            )
        else:
            fit, window_seed = _fit_window(
                window,
                priors=priors,
                position_observations=position_observations,
                inference_method=inference_method,
                inference_config=inference_config,
                initial_seed=window_seed,
            )
        fit_runtime_seconds = time.perf_counter() - fit_runtime_started
        if is_prior_predictive:
            converged = None
            mcmc_diagnostics_ok = None
            inference_status = "Prior predictive (before first fit)"
        elif inference_method == "vi":
            converged = cmdstan_inference.variational_converged(fit)
            mcmc_diagnostics_ok = None
            inference_status = f"VI converged={converged}"
        elif inference_method == "mcmc":
            converged = None
            mcmc_diagnostics_ok = _mcmc_diagnostics_ok(fit)
            inference_status = f"MCMC diagnostics passed={mcmc_diagnostics_ok}"
        else:
            converged = None
            mcmc_diagnostics_ok = None
            latest_update_ess = online_filter.last_effective_sample_size
            if latest_update_ess is None:
                latest_update_ess = online_filter.effective_sample_size
            inference_status = (
                f"{inference_method.upper()} posterior "
                f"processed={online_filter.processed_observation_count}, "
                f"latest-update ESS={latest_update_ess:.0f}/"
                f"{smc_config.particle_count}, "
                f"resamples={online_filter.resample_count}"
            )

        evaluation = metrics.evaluate_position_predictions(
            fit,
            _prepare_evaluation_window(
                reference_data,
                observation_count=specification.observation_count,
                prediction_count=specification.prediction_count,
                start_index=specification.start_index,
            ),
            credible_interval=credible_interval,
            student_t_scores=student_t_scores,
            position_variable_names=("x_prediction", "y_prediction"),
        )
        diagnostics = _posterior_diagnostics(fit)
        diagnostics.update(
            _mcmc_diagnostics(fit if inference_method == "mcmc" else None)
        )
        diagnostics.update(
            cmdstan_inference.variational_diagnostics(
                fit if inference_method == "vi" and not is_prior_predictive else None
            )
        )
        diagnostics["is_prior_predictive"] = is_prior_predictive
        if online_mode and online_filter is not None:
            diagnostics.update(_online_filter_diagnostics(online_filter, smc_config))
        table = _build_route_prediction_table(
            evaluation.prediction_table,
            specification=specification,
            window=window,
            route_x=route_x,
            route_y=route_y,
            forecast_origin_seconds=route_time_seconds[
                specification.forecast_start_index - 1
            ],
            inference_mode=inference_mode,
            inference_method=inference_method,
            converged=converged,
            mcmc_diagnostics_ok=mcmc_diagnostics_ok,
            configured_observation_count=experiment.observation_count,
            diagnostics=diagnostics,
            position_noise_std_m=experiment.position_noise_std_m,
            position_noise_seed=experiment.position_noise_seed,
        )
        table["reference_source"] = reference_source
        table["window_cycle_count"] = specification.observation_count
        origin_index = specification.forecast_start_index - 1
        table["forecast_origin_x_route"] = noisy_route_x[origin_index]
        table["forecast_origin_y_route"] = noisy_route_y[origin_index]
        table["fit_runtime_seconds"] = fit_runtime_seconds
        if include_position_covariance:
            position_uncertainty.attach_predictive_position_covariance(table, fit)
        if on_forecast is not None:
            on_forecast(table)
        if retain_predictions:
            prediction_tables.append(table)
        print(
            f"{_window_metric_summary(evaluation)}, "
            f"runtime={fit_runtime_seconds:.3f} s, {inference_status}"
        )

    if not retain_predictions:
        return pd.DataFrame(), None
    predictions = pd.concat(prediction_tables, ignore_index=True)
    summary = rolling_validation.summarize_rolling_predictions(
        predictions,
        online_inference_methods=inference.CTRV_ONLINE_INFERENCE_METHODS,
    )
    _print_summary(summary, credible_interval=credible_interval)
    _print_parameter_summary(predictions)
    return predictions, summary


def _run_br24_radar_evaluation(
    *,
    data_file,
    experiment,
    priors,
    vi_config,
    mcmc_config,
    smc_config,
    credible_interval,
    student_t_scores,
    max_windows,
    selected_window_indices,
    association_records=None,
    on_forecast=None,
    retain_predictions=True,
    complete_forecasts_only=False,
    include_position_covariance: bool = False,
):
    """Evaluate raw-radar tracking or a fixed sequence of associated BR24 fixes."""
    inference_mode, inference_method, _ = (
        inference.normalize_ctrv_rolling_inference_method(experiment.inference_method)
    )
    if experiment.position_noise_std_m != 0.0:
        raise ValueError(
            "BR24 radar evaluation does not support artificial position noise."
        )
    if inference_method == "smc" and not isinstance(
        smc_config, smc_model.SequentialMonteCarloCTRVConfig
    ):
        raise TypeError("smc_config must be a SequentialMonteCarloCTRVConfig instance.")

    associated_input = not br24_observations.is_br24_tracking_input(data_file)
    cycles = (
        br24_observations.read_br24_associated_input(data_file)
        if associated_input
        else br24_observations.read_br24_tracking_input(data_file)
    )
    reference = br24_observations.read_br24_tracking_reference(data_file)
    reference_source = "ground_truth"
    if reference is None and associated_input:
        reference = br24_observations.position_trajectory_reference(
            observations_io.read_position_trajectory(data_file)
        )
        reference_source = "observations"
    if reference is None:
        raise ValueError(
            "BR24 radar evaluation requires ground_truth_* columns for evaluation."
        )
    cycle_counters = np.asarray([cycle.cycle_counter for cycle in cycles], dtype=int)
    cycle_times = np.asarray([cycle.time_seconds for cycle in cycles], dtype=float)
    if not np.array_equal(
        reference.cycle_counters, cycle_counters
    ) or not np.array_equal(reference.time_seconds, cycle_times):
        raise ValueError("BR24 reference labels must align exactly with radar cycles.")
    if not associated_input and not cycles[0].detections:
        raise ValueError(
            "The earliest BR24 radar cycle has no detection to initialize."
        )

    windows = rolling_validation.build_online_forecast_specs(
        len(cycles),
        initial_observation_count=EVALUATION_START_OBSERVATION_COUNT,
        prediction_count=experiment.prediction_count,
        stride=experiment.stride,
    )
    if complete_forecasts_only:
        windows = [
            w for w in windows if w.prediction_count == experiment.prediction_count
        ]
        if not windows:
            raise ValueError(
                "No complete forecasts remain for the maximum prediction count."
            )
    windows = _select_window_specs(windows, selected_window_indices)
    if max_windows is not None:
        if isinstance(max_windows, bool) or max_windows < 1:
            raise ValueError("max_windows must be a positive integer or None.")
        windows = windows[:max_windows]

    tracker_options = dict(
        priors=priors,
        config=smc_config,
        seed=experiment.inference_seed,
        inference_method=inference_method,
        observation_count=(
            experiment.observation_count
            if inference_mode == "batch"
            else inference.DEFAULT_CTRV_ROLLING_OBSERVATION_COUNT
        ),
        vi_config=vi_config,
        mcmc_config=mcmc_config,
    )
    if associated_input:
        first = cycles[0]
        initial_detection_id = first.detection_id
        tracker = br24_radar_tracker.BR24BayesianRadarTracker.initialize_position(
            first.time_seconds,
            first.position,
            first.measurement_covariance,
            **tracker_options,
        )
    else:
        initial_detection_id = cycles[0].detections[0].detection_id
        tracker = br24_radar_tracker.BR24BayesianRadarTracker.initialize(
            cycles[0],
            initial_detection_id=initial_detection_id,
            **tracker_options,
        )
    _record_br24_association(association_records, cycles[0], initial_detection_id)
    processed_cycle_count = 1
    route_x = reference.x_meters
    route_y = reference.y_meters
    effective_stride = (
        experiment.prediction_count if experiment.stride is None else experiment.stride
    )
    print("=" * 72)
    print("Bayesian CTRV BR24 Radar Rolling Evaluation")
    print("=" * 72)
    print(f"Data file             : {data_file}")
    print(
        "Trajectory schema     : "
        + (
            "associated BR24 Cartesian fixes with evaluation labels"
            if associated_input
            else "raw BR24 radar cycles with evaluation labels"
        )
    )
    print("Model                 : Bayesian CTRV radar tracker")
    print(f"Inference mode        : {inference_mode.upper()}")
    print(f"Inference method      : {inference_method.upper()}")
    print(f"Evaluation starts at N: {EVALUATION_START_OBSERVATION_COUNT}")
    if inference_mode == "batch":
        print(f"Maximum batch window  : {experiment.observation_count}")
    print(f"Prediction horizon    : {experiment.prediction_count}")
    print(f"Stride                : {effective_stride}")
    print(f"Forecast origins      : {len(windows)}")
    print("Position noise        : disabled; raw radar covariance per detection")
    print("Reference labels      : evaluation only")
    if inference_mode == "online":
        _print_smc_configuration(smc_config)

    prediction_tables = []
    for number, specification in enumerate(windows, start=1):
        window_seed = experiment.inference_seed
        print(
            f"\nForecast {number}/{len(windows)}: "
            f"observations={specification.observation_count}, "
            f"predictions={specification.prediction_count}, seed={window_seed}"
        )
        fit_runtime_started = time.perf_counter()
        while processed_cycle_count < specification.forecast_start_index:
            cycle = cycles[processed_cycle_count]
            step = (
                tracker.process_measurement(cycle)
                if associated_input
                else tracker.process_cycle(cycle)
            )
            _record_br24_association(association_records, cycle, step.detection_id)
            processed_cycle_count += 1

        forecast_stop_index = (
            specification.forecast_start_index + specification.prediction_count
        )
        future_times = cycle_times[
            specification.forecast_start_index : forecast_stop_index
        ]
        fit = tracker.filter.forecast(
            future_times,
            seed=1_000_000 + window_seed,
        )
        fit_runtime_seconds = time.perf_counter() - fit_runtime_started
        # Reference labels are deliberately materialized only after the raw-radar
        # tracker has produced its forecast.  They are never passed to the tracker.
        window = _prepare_br24_reference_window(
            reference,
            observation_count=specification.observation_count,
            prediction_count=specification.prediction_count,
        )
        evaluation = metrics.evaluate_position_predictions(
            fit,
            window,
            credible_interval=credible_interval,
            student_t_scores=student_t_scores,
            position_variable_names=("x_prediction", "y_prediction"),
        )
        diagnostics = _posterior_diagnostics(fit)
        diagnostics.update(
            _radar_filter_diagnostics(tracker, inference_method, smc_config)
        )
        converged = getattr(tracker.filter, "converged", None)
        last_fit = getattr(tracker.filter, "last_fit", None)
        diagnostics.update(
            _mcmc_diagnostics(last_fit if inference_method == "mcmc" else None)
        )
        diagnostics.update(
            cmdstan_inference.variational_diagnostics(
                last_fit if inference_method == "vi" else None
            )
        )
        mcmc_diagnostics_ok = (
            _mcmc_diagnostics_ok(last_fit)
            if inference_method == "mcmc" and last_fit is not None
            else None
        )
        table = _build_route_prediction_table(
            evaluation.prediction_table,
            specification=specification,
            window=window,
            route_x=route_x,
            route_y=route_y,
            forecast_origin_seconds=cycle_times[specification.forecast_start_index - 1],
            inference_mode=inference_mode,
            inference_method=inference_method,
            converged=converged,
            mcmc_diagnostics_ok=mcmc_diagnostics_ok,
            configured_observation_count=experiment.observation_count,
            diagnostics=diagnostics,
            position_noise_std_m=0.0,
            position_noise_seed=experiment.position_noise_seed,
        )
        table["fit_runtime_seconds"] = fit_runtime_seconds
        table["reference_source"] = reference_source
        if include_position_covariance:
            position_uncertainty.attach_predictive_position_covariance(table, fit)
        if on_forecast is not None:
            on_forecast(table)
        if retain_predictions:
            prediction_tables.append(table)
        print(
            f"{_window_metric_summary(evaluation)}, "
            f"runtime={fit_runtime_seconds:.3f} s, "
            f"{inference_method.upper()} processed="
            f"{tracker.filter.processed_observation_count}, "
            f"status={diagnostics['radar_fit_status']}"
        )

    if not retain_predictions:
        return pd.DataFrame(), None
    predictions = pd.concat(prediction_tables, ignore_index=True)
    summary = rolling_validation.summarize_rolling_predictions(
        predictions,
        online_inference_methods=inference.CTRV_ONLINE_INFERENCE_METHODS,
    )
    _print_summary(summary, credible_interval=credible_interval)
    _print_parameter_summary(predictions)
    return predictions, summary


def _record_br24_association(records, cycle, detection_id):
    """Capture the selected raw fix, never the filtered state or reference labels."""
    if records is None:
        return
    position = np.full(2, np.nan)
    if isinstance(cycle, br24_observations.BR24AssociatedMeasurement):
        position = cycle.position
    elif detection_id is not None:
        detection = next(d for d in cycle.detections if d.detection_id == detection_id)
        position = br24_observations.br24_measurement_position(
            sensor_position=cycle.sensor_position,
            range_m=detection.range_m,
            azimuth_rad=detection.azimuth_rad,
        )
    records.append(
        {
            "time": cycle.time_seconds,
            "cycle_counter": cycle.cycle_counter,
            "detection_id": detection_id,
            "x": float(position[0]),
            "y": float(position[1]),
        }
    )


def _radar_filter_diagnostics(tracker, inference_method, smc_config):
    """Report causal radar progress without inventing particle diagnostics."""
    diagnostics = {
        "radar_processed_cycle_count": int(tracker.filter.processed_observation_count),
        "radar_accepted_measurement_count": getattr(
            tracker, "accepted_measurement_count", np.nan
        ),
        "radar_fit_status": getattr(tracker, "fit_status", "posterior"),
        "is_prior_predictive": bool(getattr(tracker, "is_prior_predictive", False)),
    }
    if inference_method == "smc":
        diagnostics.update(_online_filter_diagnostics(tracker.filter, smc_config))
    else:
        diagnostics.update(getattr(tracker.filter, "diagnostics", {}))
    return diagnostics


def _window_metric_summary(evaluation):
    """Format the point and probabilistic metrics of one forecast window."""
    position_errors_m = evaluation.prediction_table["position_error_m"].to_numpy(
        dtype=float
    )
    rmse_m = float(np.sqrt(np.mean(position_errors_m**2)))
    return (
        f"ADE={evaluation.ade_m:.2f} m, "
        f"FDE={evaluation.fde_m:.2f} m, "
        f"RMSE={rmse_m:.2f} m, "
        f"Mean NLPD={evaluation.mean_negative_log_predictive_density:.3f}"
    )


def _prepare_br24_reference_window(
    reference,
    *,
    observation_count,
    prediction_count,
):
    """Build an evaluation-only window from labels after a BR24 forecast."""
    stop_index = observation_count + prediction_count
    time_seconds = reference.time_seconds[:stop_index]
    return observation_window.TrajectoryWindowData(
        timestamps=pd.DatetimeIndex(
            pd.to_datetime(time_seconds, unit="s", origin="unix", utc=True)
        ),
        time_seconds=time_seconds,
        x_meters=reference.x_meters[:stop_index],
        y_meters=reference.y_meters[:stop_index],
        reference_longitude=None,
        reference_latitude=None,
        gps_speed_mps=np.full(stop_index, np.nan),
        observation_count=observation_count,
    )


def _build_evaluation_windows(
    row_count,
    *,
    online_mode,
    batch_observation_count,
    prediction_count,
    stride,
    window_mode,
):
    """Start evaluation at N=2, independently of the maximum batch window."""
    windows = rolling_validation.build_online_forecast_specs(
        row_count,
        initial_observation_count=EVALUATION_START_OBSERVATION_COUNT,
        prediction_count=prediction_count,
        stride=stride,
    )
    if online_mode:
        return windows
    batch_observation_count = numeric_validation.validate_non_negative_integer(
        "observation_count", batch_observation_count
    )
    if batch_observation_count < bayesian_model.MIN_OBSERVATION_COUNT:
        raise ValueError(
            f"Batch observation_count must be at least {bayesian_model.MIN_OBSERVATION_COUNT}."
        )
    if window_mode not in {"sliding", "expanding"}:
        raise ValueError("window_mode must be 'sliding' or 'expanding'.")
    if window_mode == "expanding":
        return windows
    return tuple(
        dataclasses.replace(
            specification,
            start_index=max(
                0, specification.forecast_start_index - batch_observation_count
            ),
            observation_count=min(
                specification.forecast_start_index, batch_observation_count
            ),
        )
        for specification in windows
    )


def _print_smc_configuration(particle_filter_config):
    """Print settings for the persistent particle filter."""
    print(f"Particles             : {particle_filter_config.particle_count}")
    print(f"Posterior draws       : {particle_filter_config.posterior_draw_count}")
    print(
        "Resampling ESS        : "
        f"{particle_filter_config.resample_ess_fraction:.0%} of particles"
    )
    print(
        "Parameter rejuvenation: Liu-West scale "
        f"{particle_filter_config.rejuvenation_scale:g}"
    )


def _select_window_specs(windows, selected_window_indices):
    """Return requested rolling windows in chronology-preserving order."""
    if selected_window_indices is None:
        return windows
    try:
        selected = tuple(selected_window_indices)
    except TypeError as error:
        raise ValueError(
            "selected_window_indices must be an iterable of indices."
        ) from error
    if not selected:
        return windows
    if any(
        isinstance(index, bool) or not isinstance(index, (int, np.integer))
        for index in selected
    ):
        raise ValueError("selected_window_indices must contain integer indices.")
    selected_set = set(selected)
    available = {specification.window_index for specification in windows}
    unknown = sorted(selected_set.difference(available))
    if unknown:
        raise ValueError(
            f"selected_window_indices contains unavailable indices: {unknown}"
        )
    return tuple(
        specification
        for specification in windows
        if specification.window_index in selected_set
    )


def _online_filter_diagnostics(online_filter, particle_filter_config):
    """Return current particle-filter diagnostics for each forecast row."""
    effective_sample_size = online_filter.last_effective_sample_size
    if effective_sample_size is None:
        effective_sample_size = online_filter.effective_sample_size
    return {
        "particle_effective_sample_size": float(effective_sample_size),
        "particle_effective_sample_size_fraction": float(
            effective_sample_size / particle_filter_config.particle_count
        ),
        "particle_resample_count": int(online_filter.resample_count),
        "particle_processed_observation_count": int(
            online_filter.processed_observation_count
        ),
        "particle_count": int(particle_filter_config.particle_count),
    }


def _advance_online_filter(
    online_filter,
    *,
    specification,
    route_time_seconds,
    noisy_route_x,
    noisy_route_y,
    priors,
    inference_seed,
    smc_config=None,
    route_covariances=None,
):
    """Initialize once or update the persistent particle filter."""
    update_stop_index = specification.forecast_start_index
    if online_filter is None:
        initial_count = update_stop_index if route_covariances is None else 1
        online_filter = smc_model.SequentialMonteCarloCTRVFilter.initialize(
            route_time_seconds[:initial_count],
            noisy_route_x[:initial_count],
            noisy_route_y[:initial_count],
            priors=priors,
            config=smc_config,
            seed=inference_seed,
            **(
                {"initial_measurement_covariance": route_covariances[0]}
                if route_covariances is not None
                else {}
            ),
        )

    update_start_index = online_filter.processed_observation_count
    if update_start_index > update_stop_index:
        raise RuntimeError(
            "Online forecast origins must advance monotonically without reset."
        )
    if route_covariances is None:
        online_filter.update_many(
            route_time_seconds[update_start_index:update_stop_index],
            noisy_route_x[update_start_index:update_stop_index],
            noisy_route_y[update_start_index:update_stop_index],
        )
    else:
        for index in range(update_start_index, update_stop_index):
            online_filter.update(
                route_time_seconds[index],
                noisy_route_x[index],
                noisy_route_y[index],
                measurement_covariance=route_covariances[index],
            )
    return online_filter


def _fit_window(
    window,
    *,
    priors,
    position_observations,
    inference_method,
    inference_config,
    initial_seed,
):
    """Fit one window and retry recoverable VI execution failures."""
    seed = initial_seed
    for attempt in range(VI_EXECUTION_RETRIES + 1):
        try:
            fit = batch_inference.fit_bayesian_ctrv_model(
                window,
                priors=priors,
                position_observations=position_observations,
                inference_method=inference_method,
                seed=seed,
                **inference_config,
            )
            return fit, seed
        except RuntimeError:
            if inference_method != "vi" or attempt == VI_EXECUTION_RETRIES:
                raise
            seed += 1
            print(f"Retrying VI with seed={seed} after CmdStan execution failure.")
    raise RuntimeError("Unreachable VI retry state.")


def _posterior_diagnostics(fit):
    """Return forecast-origin state and process-parameter medians."""
    medians = {
        name: float(np.median(reporting.posterior_variable_samples(fit, name)))
        for name in bayesian_model.PARAMETER_NAMES
    }
    return {
        "posterior_speed_at_origin_median_mps": medians["speed_at_origin"],
        "posterior_heading_at_origin_median_rad": medians["heading_at_origin"],
        "posterior_turn_rate_at_origin_median_rad_s": medians["turn_rate_at_origin"],
        "posterior_sigma_position_observation_median_m": medians[
            "sigma_position_observation"
        ],
        "posterior_sigma_speed_process_median_mps": medians["sigma_speed_process"],
        "posterior_sigma_turn_rate_process_median_rad_s": medians[
            "sigma_turn_rate_process"
        ],
    }


def _build_route_prediction_table(
    prediction_table,
    *,
    specification,
    window,
    route_x,
    route_y,
    forecast_origin_seconds,
    inference_mode,
    inference_method,
    converged,
    mcmc_diagnostics_ok,
    configured_observation_count,
    diagnostics,
    position_noise_std_m,
    position_noise_seed,
):
    """Add rolling metadata and route-wide coordinates."""
    table = prediction_table.copy()
    target_indices = np.arange(
        specification.forecast_start_index,
        specification.forecast_start_index + specification.prediction_count,
    )
    x_median_route = table["x_median"].to_numpy(dtype=float)
    y_median_route = table["y_median"].to_numpy(dtype=float)
    forecast_origin_index = specification.forecast_start_index - 1
    table.insert(0, "window_index", specification.window_index)
    table.insert(1, "window_start_index", specification.start_index)
    table.insert(2, "forecast_start_index", specification.forecast_start_index)
    table.insert(3, "target_index", target_indices)
    table.insert(4, "horizon_step", np.arange(1, len(table) + 1))
    table["observation_count"] = specification.observation_count
    table["configured_observation_count"] = (
        configured_observation_count
        if inference_method in inference.BATCH_INFERENCE_METHODS
        else np.nan
    )
    table["prediction_count"] = specification.prediction_count
    table["inference_mode"] = inference_mode
    table["inference_method"] = inference_method
    table["model_variant"] = "bayesian"
    table["converged"] = converged
    table["mcmc_diagnostics_ok"] = mcmc_diagnostics_ok
    table["position_noise_std_m"] = position_noise_std_m
    table["position_observation_noise_std_m"] = diagnostics[
        "posterior_sigma_position_observation_median_m"
    ]
    table["position_noise_seed"] = position_noise_seed
    for name, value in diagnostics.items():
        table[name] = value
    table["forecast_origin_seconds"] = float(forecast_origin_seconds)
    table["forecast_origin_x_route"] = route_x[forecast_origin_index]
    table["forecast_origin_y_route"] = route_y[forecast_origin_index]
    table["x_actual_route"] = route_x[target_indices]
    table["y_actual_route"] = route_y[target_indices]
    table["x_median_route"] = x_median_route
    table["y_median_route"] = y_median_route
    table["x_mean_route"] = table["x_mean"].to_numpy(dtype=float)
    table["y_mean_route"] = table["y_mean"].to_numpy(dtype=float)
    return table


def _load_evaluation_trajectory(data_file):
    """Load one processed local ``time,x,y`` trajectory."""
    return observations_io.read_position_trajectory(data_file)


def _prepare_evaluation_window(
    trajectory_data,
    *,
    observation_count,
    prediction_count,
    start_index,
):
    """Prepare one batch or online window, including two-position fits."""
    return observation_window.prepare_processed_trajectory_window(
        trajectory_data,
        observation_count=observation_count,
        prediction_count=prediction_count,
        start_index=start_index,
    )


def _prepare_route_coordinates(trajectory_data):
    """Return the complete run in one local east/north frame."""
    return (
        trajectory_data[
            "ground_truth_x" if "ground_truth_x" in trajectory_data else "x"
        ].to_numpy(dtype=float),
        trajectory_data[
            "ground_truth_y" if "ground_truth_y" in trajectory_data else "y"
        ].to_numpy(dtype=float),
    )


def _prepare_route_time_seconds(trajectory_data):
    """Return increasing route times required for online CTRV updates."""
    time_seconds = trajectory_data["time"].to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(time_seconds))
        or time_seconds.size < 2
        or np.any(np.diff(time_seconds) <= 0.0)
    ):
        raise ValueError(
            "Trajectory timestamps must be finite and strictly increasing."
        )
    return time_seconds


def _simulate_route_position_noise(position_count, *, position_noise_std_m, seed):
    """Draw route-wide x/y noise in the same order as the desktop predictor."""
    position_noise_std_m = numeric_validation.validate_non_negative_finite(
        "position_noise_std_m",
        position_noise_std_m,
    )
    seed = numeric_validation.validate_non_negative_integer(
        "position_noise_seed",
        seed,
    )
    if (
        isinstance(position_count, bool)
        or not isinstance(position_count, (int, np.integer))
        or position_count < 1
    ):
        raise ValueError("position_count must be a positive integer.")
    if position_noise_std_m == 0:
        zeros = np.zeros(int(position_count), dtype=float)
        return zeros, zeros.copy()
    generator = np.random.default_rng(seed)
    noise_x = generator.normal(0.0, position_noise_std_m, int(position_count))
    noise_y = generator.normal(0.0, position_noise_std_m, int(position_count))
    return noise_x, noise_y


def _build_window_position_observations(
    window,
    *,
    route_start_index,
    route_noise_x,
    route_noise_y,
    position_noise_std_m,
    noise_seed,
    route_covariances=None,
):
    """Apply the fixed route perturbation to one complete observed window."""
    route_stop_index = route_start_index + window.observation_count
    route_slice = slice(route_start_index, route_stop_index)
    observed = window.observed_slice
    return bayesian_model.PositionObservations(
        time_seconds=window.time_seconds[observed],
        x_meters=window.x_meters[observed] + route_noise_x[route_slice],
        y_meters=window.y_meters[observed] + route_noise_y[route_slice],
        position_noise_std_m=position_noise_std_m,
        noise_seed=noise_seed,
        measurement_covariances=None
        if route_covariances is None
        else route_covariances[route_slice],
    )


def _print_summary(summary, *, credible_interval):
    """Print aggregate and horizon-specific rolling metrics."""
    print("\n" + "=" * 72)
    print("Complete rolling evaluation")
    print("=" * 72)
    evaluation_count_label = (
        "Forecast origins"
        if summary.inference_mode == "online"
        else "Evaluated windows"
    )
    rows = [
        (evaluation_count_label, str(summary.window_count)),
        ("Inference mode", summary.inference_mode.upper()),
        ("Inference method", summary.inference_method.upper()),
        ("Forecasted positions", str(summary.forecast_count)),
        ("Overall ADE", f"{summary.ade_m:.2f} m"),
        ("Mean maximum-horizon FDE", f"{summary.fde_m:.2f} m"),
        ("Mean Energy Score", f"{summary.mean_energy_score_m:.2f} m"),
        (
            "Total negative log predictive density",
            f"{summary.total_negative_log_predictive_density:.3f}",
        ),
        (
            "Mean negative log predictive density",
            f"{summary.mean_negative_log_predictive_density:.3f}",
        ),
        ("Joint 2D 50% coverage", f"{summary.joint_coverage_50:.1%}"),
        ("Joint 2D 90% coverage", f"{summary.joint_coverage_90:.1%}"),
        ("Mean fit/forecast runtime", f"{summary.mean_fit_runtime_seconds:.3f} s"),
        ("Median fit/forecast runtime", f"{summary.median_fit_runtime_seconds:.3f} s"),
        (
            "Total fit/forecast time",
            rolling_validation.format_computation_time(
                summary.total_computation_time_seconds
            ),
        ),
    ]
    if summary.vi_convergence_rate is not None:
        rows.append(("VI convergence rate", f"{summary.vi_convergence_rate:.1%}"))
    if summary.mcmc_diagnostics_pass_rate is not None:
        rows.append(
            (
                "MCMC diagnostics rate",
                f"{summary.mcmc_diagnostics_pass_rate:.1%}",
            )
        )
    print(reporting.format_aligned_rows(rows))
    print("\nPer-horizon evaluation:")
    print(rolling_validation.format_per_horizon_table(summary.per_horizon_table))


def _print_parameter_summary(predictions):
    """Print one-row-per-window posterior parameter diagnostics."""
    windows = predictions.groupby("window_index", sort=True).first()
    rows = [
        (
            "Median speed at origin",
            f"{windows['posterior_speed_at_origin_median_mps'].median():.3f} m/s",
        ),
        (
            "Median absolute turn rate at origin",
            f"{windows['posterior_turn_rate_at_origin_median_rad_s'].abs().median():.6f} rad/s",
        ),
        (
            "Median observation noise",
            f"{windows['posterior_sigma_position_observation_median_m'].median():.3f} m",
        ),
        (
            "Median speed-process noise",
            f"{windows['posterior_sigma_speed_process_median_mps'].median():.3f} m/s",
        ),
        (
            "Median turn-rate-process noise",
            f"{windows['posterior_sigma_turn_rate_process_median_rad_s'].median():.6f} rad/s",
        ),
    ]
    print("\nParametric CTRV diagnostics:")
    print(reporting.format_aligned_rows(rows))


def _mcmc_rhat_max(fit):
    """Return maximum parameter/state R-hat, excluding generated quantities.

    Undefined R-hats (e.g. constant states) are skipped. Before the first fit,
    or when no parameter/state R-hat is defined, return NaN for an empty CSV cell.
    """
    if fit is None:
        return np.nan
    return float(_mcmc_parameter_summary(fit)["R_hat"].max())


def _mcmc_diagnostics(fit):
    """Summarize parameter mixing and post-warmup sampler problems per fit."""
    values = dict.fromkeys(
        (
            "mcmc_rhat_max",
            "mcmc_divergences",
            "mcmc_ess_bulk_min",
            "mcmc_ess_tail_min",
            "mcmc_treedepth_hits",
        ),
        np.nan,
    )
    if fit is None:
        return values
    summary = _mcmc_parameter_summary(fit)
    # method_variables() includes saved warmup; retain every sampling draw only.
    sampler = fit.method_variables()
    sampling_count = fit.num_draws_sampling
    divergences = sampler["divergent__"][-sampling_count:]
    treedepths = sampler["treedepth__"][-sampling_count:]
    max_depth = fit.metadata.cmdstan_config["max_depth"]
    values.update(
        mcmc_rhat_max=float(summary["R_hat"].max()),
        mcmc_divergences=int(np.sum(divergences)),
        mcmc_ess_bulk_min=float(summary["ESS_bulk"].min()),
        mcmc_ess_tail_min=float(summary["ESS_tail"].min()),
        mcmc_treedepth_hits=int(np.sum(treedepths >= max_depth)),
    )
    return values


def _mcmc_parameter_summary(fit):
    """Select model parameters and latent states, excluding generated quantities."""
    parameter_names = (
        "x_initial",
        "y_initial",
        "speed_initial",
        "speed_innovation",
        "speed_state",
        "heading_initial",
        "turn_rate_initial",
        "turn_rate_innovation",
        "turn_rate_state",
        "sigma_position_observation_excess",
        "sigma_speed_process",
        "sigma_turn_rate_process",
        "x_state",
        "y_state",
        "heading_state",
        "sigma_position_observation",
    )
    summary = fit.summary()
    base_names = summary.index.str.split("[", regex=False).str[0]
    return summary.loc[base_names.isin(parameter_names)]


def _mcmc_diagnostics_ok(fit):
    """Return whether CmdStan reports no MCMC sampler problems."""
    if not hasattr(fit, "diagnose"):
        raise TypeError("MCMC fit must provide diagnose().")
    return "no problems detected" in fit.diagnose().lower()
