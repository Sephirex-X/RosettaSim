from src.rosettasim.eval.rte.features import MetricFeatures, ScenarioRollouts
from src.rosettasim.eval.rte.protos import scenario_pb2
from waymo_open_dataset.wdl_limited.sim_agents_metrics import estimators
import tensorflow as tf
from typing import Tuple, Optional
import dataclasses
import collections
from src.rosettasim.eval.rte.waymax import compute_metric_features_waymax, j2t
from src.rosettasim.eval.rte.features import scenario_to_trajectories
from tqdm import tqdm
import torch
from waymo_open_dataset.wdl_limited.sim_agents_metrics import trajectory_features
from waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics import _reduce_average_with_validity, _compute_metametric
from waymo_open_dataset.protos import sim_agents_metrics_pb2
from src.rosettasim.eval.rte.protos import long_metrics_pb2

def compute_scenario_metrics_for_bundle_tfwrapper(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    jit_metrics,
    scenario_tf,
    scenario_rollouts: ScenarioRollouts,
    scenario_log: Optional[scenario_pb2.Scenario] = None, # type: ignore
) -> Tuple[long_metrics_pb2.SimAgentMetrics, dict]: # type: ignore

    features_fields = [field.name for field in dataclasses.fields(MetricFeatures)]
    features_fields.remove('object_id')

    # CONSOLE.log('[on yellow] Compute sim features [/]')
    sim_features = collections.defaultdict(list)



    log_trajectories = scenario_to_trajectories(scenario_log)

    evaluate_agent_ids = j2t(scenario_tf.object_metadata.ids[scenario_tf.object_metadata.is_modeled])
    # will replace log_distributions here
    log_features =  compute_metric_features_waymax(
        jit_metrics=jit_metrics, 
        scenario_tf=scenario_tf, 
        simulate_trajectories=log_trajectories,
        evaluate_agent_ids=evaluate_agent_ids,
        extend_first_dim=True
        )
        

    for simulate_trajectories in tqdm(scenario_rollouts.joint_scenes, leave=False, desc='rollouts ...'):  # n_rollout=1

        rollout_features = compute_metric_features_waymax(
                jit_metrics=jit_metrics, 
                scenario_tf=scenario_tf, 
                simulate_trajectories=simulate_trajectories,
                log_trajectory=log_trajectories,
                evaluate_agent_ids=evaluate_agent_ids,
                extend_first_dim=True
                )
        for field in features_fields:
            sim_features[field].append(getattr(rollout_features, field))

    for field in features_fields:
        if sim_features[field][0] is not None:
            sim_features[field] = torch.concat(sim_features[field], dim=0)  # n_rollout for dim=0

    sim_features = MetricFeatures(
        **sim_features, object_id=log_features.object_id,
    )
    # after unfold: linear_speed shape [n_agent, n_window, window_size],
    # num_placement shape [n_scenario=1, n_window, window_size]
    sim_features = sim_features.to_cpu()
    log_features = log_features.to_cpu()
    # ==== Average Displacement Error ====
    # This metric is not included in the scoring meta-metric, but we report it
    # to have a baseline comparison with existing Behaviour Prediction challenges.
    # We report both ADE (averaged over simulations and objects) and minADE
    # (averaged over objects, minimum over simulations).

    average_displacement_error = tf.reduce_mean(sim_features.average_displacement_error)
    min_average_displacement_error = tf.reduce_min(tf.reduce_mean(sim_features.average_displacement_error, axis=1))
    # ==== Dynamics features ====
    # Compute the log-likelihoods of speed features (first derivatives).
    # Note: For log_values we take only index=0 of the batch dimension to have
    # shape (n_objects, n_steps), as specified by
    # `log_likelihood_estimate_timeseries()`.
    linear_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
        feature_config=config.linear_speed,
        log_values=log_features.linear_speed[0],
        sim_values=sim_features.linear_speed)
    angular_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
        feature_config=config.angular_speed,
        log_values=log_features.angular_speed[0],
        sim_values=sim_features.angular_speed)
    # Get the log speed (linear and angular) validity. Since this is computed by
    # a delta between steps `i-1` and `i+1`, we verify that both of these are
    # valid (logical and).
    speed_validity, acceleration_validity = (
        trajectory_features.compute_kinematic_validity(log_features.valid[0])
    )
    # The score is computed as the sum of the log-likelihoods, filtered by
    # validity. We exponentiate the result to get a score in the range [0,1].
    linear_speed_likelihood = tf.exp(_reduce_average_with_validity(
        linear_speed_log_likelihood, speed_validity))
    angular_speed_likelihood = tf.exp(_reduce_average_with_validity(
        angular_speed_log_likelihood, speed_validity))

    # Similarly, we compute likelihoods for acceleration features. This time,
    # we have to compute a double-step validity mask, because accelerations
    # involve the validity of `i`, `i+1`, `i+2`.
    linear_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
        feature_config=config.linear_acceleration,
        log_values=log_features.linear_acceleration[0],
        sim_values=sim_features.linear_acceleration)
    angular_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
        feature_config=config.angular_acceleration,
        log_values=log_features.angular_acceleration[0],
        sim_values=sim_features.angular_acceleration)
    linear_accel_likelihood = tf.exp(_reduce_average_with_validity(
        linear_accel_log_likelihood, acceleration_validity))
    angular_accel_likelihood = tf.exp(_reduce_average_with_validity(
        angular_accel_log_likelihood, acceleration_validity))

    # Collision likelihood is computed by aggregating in time. For invalid objects
    # in the logged scenario, we need to filter possible collisions in simulation.
    # `sim_collision_indication` shape: (n_samples, n_objects).
    sim_collision_indication = tf.reduce_any(
        tf.where(log_features.valid, sim_features.collision_per_step, False),
        axis=2)
    log_collision_indication = tf.reduce_any(
        tf.where(log_features.valid, log_features.collision_per_step, False),
        axis=2)

    # Collision and distance to other objects. Again, aggregate over objects and
    # timesteps by summing the log-probabilities.
    collision_score = estimators.log_likelihood_estimate_scenario_level(
        feature_config=config.collision_indication,
        log_values=log_collision_indication[0],
        sim_values=sim_collision_indication
    )
    collision_likelihood = tf.exp(tf.reduce_mean(collision_score))

    distance_to_objects_log_likelihood = (
        estimators.log_likelihood_estimate_timeseries(
            feature_config=config.distance_to_nearest_object,
            log_values=log_features.distance_to_nearest_object[0],
            sim_values=sim_features.distance_to_nearest_object,
        )
    )
    distance_to_obj_likelihood = tf.exp(
        _reduce_average_with_validity(
            distance_to_objects_log_likelihood, log_features.valid[0]
        )
    )

    ttc_log_likelihood = estimators.log_likelihood_estimate_timeseries(
        feature_config=config.time_to_collision,
        log_values=log_features.time_to_collision[0],
        sim_values=sim_features.time_to_collision,
    )
    ttc_likelihood = tf.exp(
        _reduce_average_with_validity(ttc_log_likelihood, log_features.valid[0])
    )

    # Off-road and distance to road edge. Again, aggregate over objects and
    # timesteps by summing the log-probabilities.
    # `sim_offroad_indication` shape: (n_samples, n_objects).
    sim_offroad_indication = tf.reduce_any(
        tf.where(log_features.valid, sim_features.offroad_per_step, False),
        axis=2)
    log_offroad_indication = tf.reduce_any(
        tf.where(log_features.valid, log_features.offroad_per_step, False),
        axis=2)
    offroad_score = estimators.log_likelihood_estimate_scenario_level(
        feature_config=config.offroad_indication,
        log_values=log_offroad_indication[0],
        sim_values=sim_offroad_indication,
    )
    offroad_likelihood = tf.exp(tf.reduce_mean(offroad_score))

    # `distance_to_road_edge_log_likelihood` shape: (n_objects, n_steps).
    distance_to_road_edge_log_likelihood = (
        estimators.log_likelihood_estimate_timeseries(
            feature_config=config.distance_to_road_edge,
            log_values=log_features.distance_to_road_edge[0],
            sim_values=sim_features.distance_to_road_edge,
        )
    )
    distance_to_road_edge_likelihood = tf.exp(
        _reduce_average_with_validity(
            distance_to_road_edge_log_likelihood, log_features.valid[0]
        )
    )

    # ==== Simulated collision and offroad rates ====
    simulated_collision_rate = tf.reduce_sum(
        # `sim_collision_indication` shape: (n_samples, n_objects).
        tf.cast(sim_collision_indication, tf.int32)
    ) / tf.reduce_sum(tf.ones_like(sim_collision_indication, dtype=tf.int32))
    simulated_offroad_rate = tf.reduce_sum(
        # `sim_offroad_indication` shape: (n_samples, n_objects).
        tf.cast(sim_offroad_indication, tf.int32)
    ) / tf.reduce_sum(tf.ones_like(sim_offroad_indication, dtype=tf.int32))

    # ==== Meta-metric ====
    likelihood_metrics = {
        'linear_speed_likelihood': linear_speed_likelihood.numpy(),
        'linear_acceleration_likelihood': linear_accel_likelihood.numpy(),
        'angular_speed_likelihood': angular_speed_likelihood.numpy(),
        'angular_acceleration_likelihood': angular_accel_likelihood.numpy(),
        'distance_to_nearest_object_likelihood': (
            distance_to_obj_likelihood.numpy()
        ),
        'collision_indication_likelihood': collision_likelihood.numpy(),
        'time_to_collision_likelihood': ttc_likelihood.numpy(),
        'distance_to_road_edge_likelihood': (
            distance_to_road_edge_likelihood.numpy()
        ),
        'offroad_indication_likelihood': offroad_likelihood.numpy(),
    }

    metametric = _compute_metametric(
        config, sim_agents_metrics_pb2.SimAgentMetrics(**likelihood_metrics))

    return sim_agents_metrics_pb2.SimAgentMetrics(
        scenario_id=scenario_rollouts.scenario_id,
        metametric=metametric,
        average_displacement_error=average_displacement_error,
        min_average_displacement_error=min_average_displacement_error,
        simulated_collision_rate=simulated_collision_rate.numpy(),
        simulated_offroad_rate=simulated_offroad_rate.numpy(),
        **likelihood_metrics,
    ), dict()
