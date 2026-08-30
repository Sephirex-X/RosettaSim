from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Optional
from src.rosettasim.eval.rte.features import ObjectTrajectories
import dataclasses
from src.rosettasim.eval.rte.protos import scenario_pb2, long_metrics_pb2
from src.rosettasim.eval.rte.features import MetricFeatures

from waymo_open_dataset.utils.sim_agents import submission_specs
import torch

if TYPE_CHECKING:
    from waymax.datatypes import object_state
from src.rosettasim.eval.rte.preprocess import AGENT_STATE
from src.rosettasim.metrics import interaction as interact_features
from src.rosettasim.metrics import placement as placement_features
from src.rosettasim.eval.rte.features import LogDistributions, ScenarioRollouts,log_likelihood_estimate_timeseries, _reduce_average_with_validity, _reduce_mean,trajectory_features, WINDOWS_SIZE, _compute_metametric, _compute_metametric_long, _get_log_distributions
from tqdm import tqdm
import collections
import copy
import os
from src.rosettasim.eval.rte.pickle_compat import load_pickle
from src.rosettasim.eval.rte.judge_data import policy_out2SD_in
from torch_geometric.data import  Batch
from src.rosettasim.eval.rte.retrieval import wasserstein_distance_gaussian_matrix


def compute_window_log_distributions(metrics_config, log_features):
    return LogDistributions(
        linear_speed = _get_log_distributions('linear_speed',
            metrics_config.linear_speed, log_features.linear_speed,
        ),
        linear_acceleration = _get_log_distributions('linear_acceleration',
            metrics_config.linear_acceleration, log_features.linear_acceleration,
        ),
        angular_speed = _get_log_distributions('angular_speed',
            metrics_config.angular_speed, log_features.angular_speed,
        ),
        angular_acceleration = _get_log_distributions('angular_acceleration',
            metrics_config.angular_acceleration, log_features.angular_acceleration,
        ),
        distance_to_nearest_object = _get_log_distributions('distance_to_nearest_object',
            metrics_config.distance_to_nearest_object, log_features.distance_to_nearest_object,
        ),
        collision_indication = _get_log_distributions('collision_indication',
            metrics_config.collision_indication,
            torch.any(
                torch.where(log_features.valid, log_features.collision_per_step, False), dim=1
            )[..., None],  # add a dummy time dimension
            estimate_method = 'bernoulli',
        ),
        time_to_collision = _get_log_distributions('time_to_collision',
            metrics_config.time_to_collision, log_features.time_to_collision,
        ),
        num_placement = _get_log_distributions('num_placement',
            metrics_config.num_placement, log_features.num_placement.float(),
        ),
        num_removement = _get_log_distributions('num_removement',
            metrics_config.num_removement, log_features.num_removement.float(),
        ),
        distance_placement = _get_log_distributions('distance_placement',
            metrics_config.distance_placement, log_features.distance_placement,
        ),
        distance_removement = _get_log_distributions('distance_removement',
            metrics_config.distance_removement, log_features.distance_removement,
        ),
        distance_to_road_edge=_get_log_distributions('distance_to_road_edge',
            metrics_config.distance_to_road_edge, log_features.distance_to_road_edge,
        ),

        offroad_indication=_get_log_distributions('offroad_indication',
                                                    metrics_config.offroad_indication,
                                                    torch.any(torch.where(log_features.valid, log_features.offroad_per_step, False), dim=1)[..., None],  # add a dummy time dimension
                                                    estimate_method='bernoulli',
        )
        
    )


def j2t(x_jax):
    import jax
    from jax import dlpack as jax_dlpack
    from torch.utils import dlpack as torch_dlpack

    if jax.__version__ < '0.7.0':
        
        x_torch = torch_dlpack.from_dlpack(jax_dlpack.to_dlpack(x_jax))
    else:
        x_torch = torch_dlpack.from_dlpack(x_jax)
    return x_torch


def convert_trajectories_to_waymax(
    trajectories: ObjectTrajectories, 
    max_num_objects: Optional[int] = None,
    is_model_mask: Optional[torch.Tensor] = None
) -> Tuple[object_state.Trajectory, object_state.ObjectMetadata]:
    from jax import numpy as jnp
    from waymax.datatypes import object_state

    """Converts the infgen trajectory to waymax trajectory and metadata dataclasses.

    This function performs the following key conversions:
    1.  Calculates velocities (vel_x, vel_y) from position data using finite differences.
    2.  Generates timestamps assuming a standard 10Hz frequency (0.1s steps).
    3.  Maps corresponding fields directly (e.g., x, y, z, dimensions).
    4.  Computes metadata flags (is_sdc, is_valid, is_modeled).
    5.  Populates placeholder fields not available in the source data.
    6.  Pads all output fields to `max_num_objects` if provided.

    Args:
        trajectories: An ObjectTrajectories object containing trajectory data.
                     All tensors are expected to be JAX arrays or convertible to them.
        max_num_objects: If set, the first dimension of all output tensors will be
                         padded to this size. Numeric fields are padded with -1,
                         and boolean mask fields are padded with False.

    Returns:
        A tuple containing:
        - trajectory: A waymax.object_state.Trajectory object.
        - metadata: A waymax.object_state.ObjectMetadata object.
    """
    # move evrything into numpy
    trajectories = trajectories.to_numpy()

    if not trajectories.x.shape:
        raise ValueError("Input trajectory `x` field cannot be empty.")

    num_objects, num_timesteps = trajectories.x.shape
    
    # --- 1. Calculate Trajectory Fields ---

    # Assume a standard 10Hz sampling rate (0.1 seconds per step)
    dt_seconds = 0.1

    # Calculate velocity using backward difference for t > 0
    # and forward difference for t = 0.
    vel_x = jnp.zeros_like(trajectories.x)
    vel_y = jnp.zeros_like(trajectories.y)

    # Velocity for steps t > 0
    vel_x = vel_x.at[..., 1:].set(
        (trajectories.x[..., 1:] - trajectories.x[..., :-1]) / dt_seconds
    )
    vel_y = vel_y.at[..., 1:].set(
        (trajectories.y[..., 1:] - trajectories.y[..., :-1]) / dt_seconds
    )

    # Set velocity at step t = 0 to be the same as t = 1
    if num_timesteps > 1:
        vel_x = vel_x.at[..., 0].set(vel_x[..., 1])
        vel_y = vel_y.at[..., 0].set(vel_y[..., 1])
    
    # Generate timestamps in microseconds
    timestamps = jnp.arange(num_timesteps) * int(dt_seconds * 1_000_000)
    broadcast_timestamps = jnp.broadcast_to(
        timestamps, (num_objects, num_timesteps)
    )

    trajectory = object_state.Trajectory(
        x=trajectories.x,
        y=trajectories.y,
        z=trajectories.z,
        vel_x=vel_x,
        vel_y=vel_y,
        yaw=trajectories.heading,
        valid=trajectories.valid.astype(jnp.bool_),
        timestamp_micros=broadcast_timestamps,
        length=trajectories.length,
        width=trajectories.width,
        height=trajectories.height,
    )

    # --- 2. Calculate Metadata Fields ---
    
    # For time-independent metadata, we assume the value is constant across time.
    # We take the value from the first timestep.
    # If object_id has shape (num_objects), use it directly.
    ids = trajectories.object_id
    if ids.ndim > 1:
        ids = ids[:, 0]
        
    object_types = trajectories.object_type
    if object_types.ndim > 1:
        object_types = object_types[:, 0]

    # The SDC (Self-Driving Car) is identified by the `av_id`.
    is_sdc = jnp.zeros(num_objects, dtype=jnp.bool_)
    if trajectories.av_id is not None:
        is_sdc = (ids == trajectories.av_id)
        
    # An object is valid if it's marked as valid in at least one timestep.
    is_valid_in_segment = jnp.any(trajectory.valid, axis=-1)

    if is_model_mask is not None:
        is_modeled = is_model_mask.numpy()
    else:
        is_modeled = jnp.ones_like(is_valid_in_segment, dtype=jnp.bool_)  # Assume all valid objects are modeled.

    metadata = object_state.ObjectMetadata(
        ids=ids.astype(jnp.int32),
        object_types=object_types.astype(jnp.int32) + 1, # in waymax 0 is unset
        is_sdc=is_sdc,
        # Assume all valid objects are to be modeled.
        is_modeled=is_modeled, # this is equal to evaluate_object_mask in InfGen
        is_valid=is_valid_in_segment,
        # `objects_of_interest` and `is_controlled` cannot be inferred from
        # the source data, so we create False placeholders.
        objects_of_interest=jnp.zeros(num_objects, dtype=jnp.bool_),
        is_controlled=jnp.zeros(num_objects, dtype=jnp.bool_),
    )
    
    # --- 3. Pad to max_num_objects if specified ---
    if max_num_objects is not None and num_objects < max_num_objects:
        pad_size = max_num_objects - num_objects

        # Helper to create padding and concatenate
        def _pad(tensor, pad_val):
            if tensor.ndim == 2:  # Trajectory data (num_objects, num_timesteps)
                pad_shape = (pad_size, tensor.shape[1])
            else:  # Metadata (num_objects,)
                pad_shape = (pad_size,)
            
            padding = jnp.full(pad_shape, pad_val, dtype=tensor.dtype)
            return jnp.concatenate([tensor, padding], axis=0)

        # Pad trajectory fields
        trajectory = trajectory.replace(
            x=_pad(trajectory.x, -1.0),
            y=_pad(trajectory.y, -1.0),
            z=_pad(trajectory.z, -1.0),
            vel_x=_pad(trajectory.vel_x, -1.0),
            vel_y=_pad(trajectory.vel_y, -1.0),
            yaw=_pad(trajectory.yaw, -1.0),
            valid=_pad(trajectory.valid, False),
            timestamp_micros=_pad(trajectory.timestamp_micros, -1),
            length=_pad(trajectory.length, -1.0),
            width=_pad(trajectory.width, -1.0),
            height=_pad(trajectory.height, -1.0),
        )

        # Pad metadata fields
        metadata = metadata.replace(
            ids=_pad(metadata.ids, -1),
            object_types=_pad(metadata.object_types, 0),
            is_sdc=_pad(metadata.is_sdc, False),
            is_modeled=_pad(metadata.is_modeled, False),
            is_valid=_pad(metadata.is_valid, False),
            objects_of_interest=_pad(metadata.objects_of_interest, False),
            is_controlled=_pad(metadata.is_controlled, False),
        )

    return trajectory, metadata

def compute_metric_features_waymax(
        jit_metrics ,
        scenario_tf,
        simulate_trajectories: ObjectTrajectories,
        log_trajectory: Optional[ObjectTrajectories] = None,
        evaluate_agent_ids = None,
        extend_first_dim: bool = False,
)-> MetricFeatures:
    # The validation mask is not padding yet
    # The simulate_trajectories is [number_objs, num_steps (e.g. 91)]
    if evaluate_agent_ids is not None:
        # for defult the simulate_trajectories is on cpu
        #! commented after refbuttall, old implement using, evaluate_agent_ids from scenariotf
        # evaluate_agent_ids = evaluate_agent_ids.cpu()
        # # indices = _arg_gather(simulate_trajectories.object_id, evaluate_agent_ids)
        # evaluate_object_mask = torch.isin(simulate_trajectories.object_id, evaluate_agent_ids).bool()
        # evaluate_trajectories = simulate_trajectories.gather_objects_by_id(evaluate_agent_ids)
        # print('Waymax_AOI_ids:', evaluate_agent_ids)
        # evaluate_traj_mask = evaluate_trajectories.valid.bool()
        #! end
        evaluate_trajectories = simulate_trajectories.gather_objects_by_id(evaluate_agent_ids)
        evaluate_traj_mask = evaluate_trajectories.valid.bool()
        evaluate_object_mask = torch.isin(simulate_trajectories.object_id, evaluate_agent_ids).bool()
    else:
        evaluate_object_mask = torch.ones(len(simulate_trajectories.object_id)).bool()
        evaluate_traj_mask = simulate_trajectories.valid.bool()

    # This is means pre-located space
    max_num_objects = scenario_tf.object_metadata.num_objects
    simulate_trajectories_, simulate_metadata = convert_trajectories_to_waymax(simulate_trajectories, max_num_objects, is_model_mask = evaluate_object_mask)

    if log_trajectory is not None:
        log_trajectories_, _ = convert_trajectories_to_waymax(log_trajectory, max_num_objects)
    
    scenario_waymax = dataclasses.replace(
        scenario_tf,
        sim_trajectory=simulate_trajectories_,
        log_trajectory=simulate_trajectories_ if log_trajectory is None else log_trajectories_,
        timestep=simulate_trajectories_.num_timesteps,  # end of the simulation
        object_metadata=simulate_metadata,
    )
    try:
        result = jit_metrics(scenario_waymax)
    except:
        import pdb; pdb.set_trace()
        raise RuntimeError("Waymax metrics computation failed.")
        exit(0)
    #[max_num_agents, num_steps]
    validity_mask = j2t(simulate_trajectories_.valid)
    # which agents are modeled before padding
    original_mask = j2t(simulate_metadata.is_modeled) #[num_objects, ]

    linear_speed = j2t(result['wosac_kinematic'][0].value)
    linear_accel = j2t(result['wosac_kinematic'][1].value)
    angular_speed = j2t(result['wosac_kinematic'][2].value)
    angular_accel = j2t(result['wosac_kinematic'][3].value)

    distance_to_nearest_object = j2t(result['distance_to_nearest_object'].value)
    times_to_collision = j2t(result['times_to_collision'].value)
    distance_to_road_edge = j2t(result['distance_to_road_edge'].value)

    # mask the padding one and trim the timestep
    linear_speed, linear_accel, angular_speed, angular_accel, distance_to_nearest_object, times_to_collision, distance_to_road_edge, validity_mask = (
        map(lambda t: t[original_mask, submission_specs.CURRENT_TIME_INDEX + 1:],
            [linear_speed, linear_accel, angular_speed, angular_accel, distance_to_nearest_object, times_to_collision, distance_to_road_edge,validity_mask])
    )

    validity_mask = torch.logical_and(validity_mask, evaluate_traj_mask[:, submission_specs.CURRENT_TIME_INDEX + 1:].to(validity_mask.device))

    is_colliding_per_step = torch.lt(distance_to_nearest_object, 0)

    is_offroad_per_step = torch.gt(distance_to_road_edge, 0)
    # if we have ade, only use in standard evaluation, therefore we have log_trajectory
    if 'ade' in result and log_trajectory is not None:
        average_displacement_error = j2t(result['ade'].value)
        average_displacement_error = average_displacement_error[original_mask, submission_specs.CURRENT_TIME_INDEX + 1:]
        log_validity_mask = j2t(log_trajectories_.valid)[original_mask, submission_specs.CURRENT_TIME_INDEX + 1:]
        # ! Here is a little special treatment for ADE calculation, the offical doc calculation the history part as well 
        # ! see waymo_open_dataset/wdl_limited/sim_agents_metrics/metric_features.py 152:162
        object_validate_step = torch.sum(log_validity_mask, dim=1) + submission_specs.CURRENT_TIME_INDEX + 1 # [n_agent,]
        average_displacement_error = torch.sum(torch.where(log_validity_mask, average_displacement_error, 0.0), axis=1) / object_validate_step
    else:
        average_displacement_error = None
    # we put Infgen version of implementation of ttc metrics here instead of waymax, will overwrite the waymax one, and we don't care the AOI for now
    times_to_collision =interact_features.compute_time_to_collision_with_object_in_front(
            center_x=simulate_trajectories.x,
            center_y=simulate_trajectories.y,
            length=simulate_trajectories.length,
            width=simulate_trajectories.width,
            heading=simulate_trajectories.heading,
            valid=simulate_trajectories.valid,
            evaluated_object_mask=evaluate_object_mask,
            seconds_per_step=submission_specs.STEP_DURATION_SECONDS,
        ).to(original_mask.device)
    times_to_collision = times_to_collision[:, submission_specs.CURRENT_TIME_INDEX + 1:]
    # we put Infgen version of implementation of placement metrics here instead of waymax
    # !! we don't care placement for NOW
    n_agent, n_step_10hz = linear_speed.shape
    # token_shift which is 5 always for 10hz
    token_shift = 5
    num_placement = torch.zeros((n_step_10hz // token_shift,))
    num_removement = torch.zeros((n_step_10hz // token_shift,))
    distance_placement = torch.zeros((n_agent, n_step_10hz // token_shift))
    distance_removement = torch.zeros((n_agent, n_step_10hz // token_shift))

    # ! Placement
    if simulate_trajectories.av_id == simulate_trajectories.processed_av_id == -1 \
        or evaluate_agent_ids is not None:
    # if True:
        n_agent, n_step_10hz = linear_speed.shape
        num_placement = torch.zeros((n_step_10hz // token_shift,))
        num_removement = torch.zeros((n_step_10hz // token_shift,))
        distance_placement = torch.zeros((n_agent, n_step_10hz // token_shift))
        distance_removement = torch.zeros((n_agent, n_step_10hz // token_shift))
    else:
        assert simulate_trajectories.av_id == simulate_trajectories.processed_av_id, \
                f"Got duplicated av_id: {simulate_trajectories.av_id} and {simulate_trajectories.processed_av_id}"
        num_placement, num_removement = (
            placement_features.compute_num_placement(
                state=simulate_trajectories.state,
                valid=simulate_trajectories.token_valid,
                av_id=simulate_trajectories.processed_av_id,
                object_id=simulate_trajectories.processed_object_id,
                agent_state=AGENT_STATE,
            )
        )
        num_placement = num_placement[(submission_specs.CURRENT_TIME_INDEX +1) // token_shift:]
        num_removement = num_removement[(submission_specs.CURRENT_TIME_INDEX + 1) // token_shift:]

        distance_placement, distance_removement = (
            placement_features.compute_distance_placement(
                position=simulate_trajectories.token_pos,
                state=simulate_trajectories.state,
                valid=simulate_trajectories.valid,
                av_id=simulate_trajectories.processed_av_id,
                object_id=simulate_trajectories.processed_object_id,
                agent_state=AGENT_STATE,
            )
        )
        distance_placement = distance_placement[:, (submission_specs.CURRENT_TIME_INDEX + 1) // token_shift:]
        distance_removement = distance_removement[:, (submission_specs.CURRENT_TIME_INDEX + 1) // token_shift:]

    if extend_first_dim:
        return MetricFeatures(
            object_id=simulate_trajectories.object_id,
            valid=validity_mask[None, ...],
            # kinematic
            linear_speed=linear_speed[None, ...],
            linear_acceleration=linear_accel[None, ...],
            angular_speed=angular_speed[None, ...],
            angular_acceleration=angular_accel[None, ...],
            # interact
            distance_to_nearest_object=distance_to_nearest_object[None, ...],
            collision_per_step=is_colliding_per_step[None, ...],
            time_to_collision=times_to_collision[None, ...],
            # map
            distance_to_road_edge=distance_to_road_edge[None, ...],
            offroad_per_step=is_offroad_per_step[None, ...],
            # # placement
            num_placement=num_placement[None, None, ...],
            num_removement=num_removement[None, None, ...],
            distance_placement=distance_placement[None, ...],
            distance_removement=distance_removement[None, ...],
            average_displacement_error=average_displacement_error[None, ...] if average_displacement_error is not None else None,
        )
    else:
        return MetricFeatures(
                object_id=simulate_trajectories.object_id,
                valid=validity_mask,
                # kinematic
                linear_speed=linear_speed,
                linear_acceleration=linear_accel,
                angular_speed=angular_speed,
                angular_acceleration=angular_accel,
                # interact
                distance_to_nearest_object=distance_to_nearest_object,
                collision_per_step=is_colliding_per_step,
                time_to_collision=times_to_collision,
                # map
                distance_to_road_edge=distance_to_road_edge,
                offroad_per_step=is_offroad_per_step,
                # # placement
                num_placement=num_placement[None, ...],
                num_removement=num_removement[None, ...],
                distance_placement=distance_placement,
                distance_removement=distance_removement,
                average_displacement_error=average_displacement_error if average_displacement_error is not None else None,
        )


def compute_scenario_metrics_for_bundle(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    log_distributions: LogDistributions,
    jit_metrics,
    scenario_tf,
    scenario_rollouts: ScenarioRollouts,
    scenario_log: Optional[scenario_pb2.Scenario] = None, # type: ignore
    shift: int = 5,
) -> Tuple[long_metrics_pb2.SimAgentMetrics, dict]: # type: ignore

    features_fields = [field.name for field in dataclasses.fields(MetricFeatures)]
    features_fields.remove('object_id')
    features_fields.remove('average_displacement_error')

    # CONSOLE.log('[on yellow] Compute sim features [/]')
    sim_features = collections.defaultdict(list)
    
    for simulate_trajectories in tqdm(scenario_rollouts.joint_scenes, leave=False, desc='rollouts ...'):  # n_rollout=1
        rollout_features = compute_metric_features_waymax(
                jit_metrics=jit_metrics, 
                scenario_tf=scenario_tf, 
                simulate_trajectories=simulate_trajectories,
                evaluate_agent_ids=None,
                )

        for field in features_fields:
            sim_features[field].append(getattr(rollout_features, field))

    for field in features_fields:
        if sim_features[field][0] is not None:
            sim_features[field] = torch.concat(sim_features[field], dim=0)  # n_rollout for dim=0

    sim_features = MetricFeatures(
        **sim_features, object_id=None, average_displacement_error=None
    )
    # after unfold: linear_speed shape [n_agent, n_window, window_size],
    # num_placement shape [n_scenario=1, n_window, window_size]
    # sim_features = sim_features.to_cpu()
    flattened_sim_features = copy.deepcopy(sim_features)
    #! debug patch for placememt feature valid mask
    ''' 
    by the def of tokenization the valid & state should be like 
    valid: 0 0 1 1 1 0 0
    state: 0 2 1 1 3 0 0
    but in placement metric the valid should be looks like
    valid: 0 1 1 1 1 0 0 
    to inclued the inserted step.
    '''
    valid_mask_patch = sim_features.valid.clone()
    first_valid_idx = torch.argmax(valid_mask_patch.int(), dim=1)  # [n_agent, ]
    lower_indices = torch.clamp(first_valid_idx-5, min=0)
    upper_indices = torch.clamp(first_valid_idx+1, max=valid_mask_patch.shape[1])
    # expand into 5 steps, as defined in tokenization
    indices = torch.arange(valid_mask_patch.shape[1], device=valid_mask_patch.device).unsqueeze(0)
    mask_patch = (indices >= lower_indices.unsqueeze(1)) & (indices < upper_indices.unsqueeze(1))
    valid_mask_patch = valid_mask_patch | mask_patch
    placement_valid_mask_patch = valid_mask_patch.unfold(1, WINDOWS_SIZE, shift).to('cuda')
    #! end debug patch for placememt feature valid mask
    sim_features = sim_features.unfold(size=WINDOWS_SIZE, step=shift)
    sim_features = sim_features.to_cuda()
    flattened_sim_features=flattened_sim_features.to_cuda()
    ## ! compute metrics
    
    # ! kinematics-related metrics
    linear_speed_log_likelihood = log_likelihood_estimate_timeseries(
        field='linear_speed',
        feature_config=config.linear_speed,
        sim_values=sim_features.linear_speed,
        log_distributions=log_distributions.linear_speed,
        calc_distribution_distance=True
    )
    angular_speed_log_likelihood = log_likelihood_estimate_timeseries(
        field='angular_speed',
        feature_config=config.angular_speed,
        sim_values=sim_features.angular_speed,
        log_distributions=log_distributions.angular_speed,
        calc_distribution_distance=True
    )
    speed_validity, acceleration_validity = (
        trajectory_features.compute_kinematic_validity(flattened_sim_features.valid)
    )
    speed_validity = speed_validity.unfold(1, size=WINDOWS_SIZE, step=shift)
    acceleration_validity = acceleration_validity.unfold(1, size=WINDOWS_SIZE, step=shift)

    # CONSOLE.log(f'linear_speed_likelihood: {linear_speed_likelihood}')
    # CONSOLE.log(f'angular_speed_likelihood: {angular_speed_likelihood}')

    linear_accel_log_likelihood = log_likelihood_estimate_timeseries(
        field='linear_acceleration',
        feature_config=config.linear_acceleration,
        sim_values=sim_features.linear_acceleration,
        log_distributions=log_distributions.linear_acceleration,
        calc_distribution_distance=True
    )
    angular_accel_log_likelihood = log_likelihood_estimate_timeseries(
        field='angular_acceleration',
        feature_config=config.angular_acceleration,
        sim_values=sim_features.angular_acceleration,
        log_distributions=log_distributions.angular_acceleration,
        calc_distribution_distance=True
    )

    # linear_speed_likelihood = torch.exp(_reduce_average_with_validity(
    #         linear_speed_log_likelihood, speed_validity))
    # angular_speed_likelihood = torch.exp(_reduce_average_with_validity(
    #     angular_speed_log_likelihood, speed_validity))
    # linear_accel_likelihood = torch.exp(_reduce_average_with_validity(
    #     linear_accel_log_likelihood, acceleration_validity))
    # angular_accel_likelihood = torch.exp(_reduce_average_with_validity(
    #     angular_accel_log_likelihood, acceleration_validity))
    
    #! after rebuttal, if calc_distribution_distance for kinematics
    speed_validity = linear_speed_log_likelihood != 0
    acceleration_validity = linear_accel_log_likelihood != 0
    linear_speed_likelihood = _reduce_average_with_validity(
        linear_speed_log_likelihood, speed_validity)
    angular_speed_likelihood = _reduce_average_with_validity(
        angular_speed_log_likelihood, speed_validity)
    linear_accel_likelihood = _reduce_average_with_validity(
        linear_accel_log_likelihood, acceleration_validity)
    angular_accel_likelihood = _reduce_average_with_validity(
        angular_accel_log_likelihood, acceleration_validity)
    #! end

    # ! collision and distance to other objects.

    sim_collision_indication = torch.any(
        torch.where(sim_features.valid, sim_features.collision_per_step, False),
        dim=2)[..., None]  # add a dummy time dimension

    collision_score = log_likelihood_estimate_timeseries(
        field='collision_indication',
        feature_config=config.collision_indication,
        sim_values=sim_collision_indication,
        log_distributions=log_distributions.collision_indication,
        estimate_method='bernoulli',
    )
    collision_likelihood = torch.exp(torch.mean(collision_score))

    distance_to_objects_log_likelihod = log_likelihood_estimate_timeseries(
        field='distance_to_nearest_object',
        feature_config=config.distance_to_nearest_object,
        sim_values=sim_features.distance_to_nearest_object,
        log_distributions=log_distributions.distance_to_nearest_object,
    )
    distance_to_objects_valid = sim_features.valid & (
        (sim_features.distance_to_nearest_object >= config.distance_to_nearest_object.histogram.min_val) &
        (sim_features.distance_to_nearest_object <= config.distance_to_nearest_object.histogram.max_val)
    )
    distance_to_objects_likelihod = torch.exp(_reduce_average_with_validity(
        distance_to_objects_log_likelihod, distance_to_objects_valid))

    ttc_log_likelihood = log_likelihood_estimate_timeseries(
        field='time_to_collision',
        feature_config=config.time_to_collision,
        sim_values=sim_features.time_to_collision,
        log_distributions=log_distributions.time_to_collision,
    )
    ttc_likelihood = torch.exp(_reduce_average_with_validity(
        ttc_log_likelihood, sim_features.valid))
    
    # ! map-related metrics
    sim_offroad_indication = torch.any(
        torch.where(sim_features.valid, sim_features.offroad_per_step , False),
        dim=2)[..., None]  # add a dummy time dimension
    offroad_score = log_likelihood_estimate_timeseries(
        field='offroad_indication',
        feature_config=config.offroad_indication,
        sim_values=sim_offroad_indication,
        log_distributions=log_distributions.offroad_indication,
        estimate_method='bernoulli',
    )
    offroad_likelihood = torch.exp(torch.mean(offroad_score))

    distance_to_road_edge_log_likelihood = log_likelihood_estimate_timeseries(
        field='distance_to_road_edge',
        feature_config=config.distance_to_road_edge,
        sim_values=sim_features.distance_to_road_edge,
        log_distributions=log_distributions.distance_to_road_edge,
    )

    distance_to_road_edge_validity = sim_features.valid & (
        (sim_features.distance_to_road_edge > config.distance_to_road_edge.histogram.min_val) &
        (sim_features.distance_to_road_edge < config.distance_to_road_edge.histogram.max_val)
    )
    distance_to_road_edge_likelihood = torch.exp(_reduce_average_with_validity(
        distance_to_road_edge_log_likelihood, distance_to_road_edge_validity))


    # ==== Simulated collision and offroad rates ====
    simulated_collision_rate = torch.sum(
        sim_collision_indication.long()
    ) / torch.sum(torch.ones_like(sim_collision_indication).long())
    
    simulated_offroad_rate = torch.sum(
        sim_offroad_indication.long()
    ) / torch.sum(torch.ones_like(sim_offroad_indication).long())
    # ! placement
    num_placement_score = log_likelihood_estimate_timeseries(
        field='num_placement',
        feature_config=config.num_placement,
        sim_values=sim_features.num_placement.float(),
        log_distributions=log_distributions.num_placement,
        calc_distribution_distance=True
    )
    num_placement_likelihood = num_placement_score
    # num_placement_likelihood = torch.exp(torch.mean(num_placement_log_likelihood))
    num_removement_score = log_likelihood_estimate_timeseries(
        field='num_removement',
        feature_config=config.num_removement,
        sim_values=sim_features.num_removement.float(),
        log_distributions=log_distributions.num_removement,
        calc_distribution_distance=True
    )
    num_removement_likelihood = num_removement_score
    # num_removement_likelihood = torch.exp(torch.mean(num_removement_log_likelihood))

    distance_placement_log_likelihood = log_likelihood_estimate_timeseries(
        field='distance_placement',
        feature_config=config.distance_placement,
        sim_values=sim_features.distance_placement,
        log_distributions=log_distributions.distance_placement,
    )
    distance_placement_validity = placement_valid_mask_patch.unfold(-1, shift, shift)[..., 0] & (
        (sim_features.distance_placement > config.distance_placement.histogram.min_val) &
        (sim_features.distance_placement < config.distance_placement.histogram.max_val)
    )
    distance_placement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_placement_log_likelihood, distance_placement_validity))
    # 
    distance_removement_log_likelihood = log_likelihood_estimate_timeseries(
        field='distance_removement',
        feature_config=config.distance_removement,
        sim_values=sim_features.distance_removement,
        log_distributions=log_distributions.distance_removement,
    )
    distance_removement_validity = sim_features.valid.unfold(-1, shift, shift)[..., 0] & (
        (sim_features.distance_removement > config.distance_removement.histogram.min_val) &
        (sim_features.distance_removement < config.distance_removement.histogram.max_val)
    )
    distance_removement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_removement_log_likelihood, distance_removement_validity))
    # ==== Meta metric ====
    likelihood_metrics = {
        'linear_speed_likelihood': float(_reduce_mean(linear_speed_likelihood.cpu()).numpy()),
        'linear_acceleration_likelihood': float(_reduce_mean(linear_accel_likelihood.cpu()).numpy()),
        'angular_speed_likelihood': float(_reduce_mean(angular_speed_likelihood.cpu()).numpy()),
        'angular_acceleration_likelihood': float(_reduce_mean(angular_accel_likelihood.cpu()).numpy()),
        'distance_to_nearest_object_likelihood': float(_reduce_mean(distance_to_objects_likelihod.cpu()).numpy()),
        'collision_indication_likelihood': float(_reduce_mean(collision_likelihood.cpu()).numpy()),
        'time_to_collision_likelihood': float(_reduce_mean(ttc_likelihood.cpu()).numpy()),
        'num_placement_likelihood': float(_reduce_mean(num_placement_likelihood.cpu()).numpy()),
        'num_removement_likelihood': float(_reduce_mean(num_removement_likelihood.cpu()).numpy()),
        'distance_placement_likelihood': float(_reduce_mean(distance_placement_likelihood.cpu()).numpy()),
        'distance_removement_likelihood': float(_reduce_mean(distance_removement_likelihood.cpu()).numpy()),
        # newly added map
        'offroad_indication_likelihood': float(_reduce_mean(offroad_likelihood.cpu()).numpy()),
        'distance_to_road_edge_likelihood': float(_reduce_mean(distance_to_road_edge_likelihood.cpu()).numpy()),
    }

    # likelihood_metrics_long = {
    #     'linear_speed_likelihood': _reduce_mean(linear_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'linear_acceleration_likelihood': _reduce_mean(linear_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'angular_speed_likelihood': _reduce_mean(angular_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'angular_acceleration_likelihood': _reduce_mean(angular_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'distance_to_nearest_object_likelihood': _reduce_mean(distance_to_objects_likelihod.cpu(), dim=0).unsqueeze(dim=0),
    #     'collision_indication_likelihood': _reduce_mean(torch.exp(torch.mean(collision_score.cpu(), dim=-1)), dim=0).unsqueeze(dim=0),
    #     'time_to_collision_likelihood': _reduce_mean(ttc_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'num_placement_likelihood': torch.exp(torch.mean(num_placement_log_likelihood.cpu(), dim=-1)),
    #     'num_removement_likelihood': torch.exp(torch.mean(num_removement_log_likelihood.cpu(), dim=-1)),
    #     'distance_placement_likelihood': _reduce_mean(distance_placement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     'distance_removement_likelihood': _reduce_mean(distance_removement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    #     # newly added map
    #     'offroad_indication_likelihood': _reduce_mean(torch.exp(torch.mean(offroad_score.cpu(), dim=-1)), dim=0).unsqueeze(dim=0),
    #     'distance_to_road_edge_likelihood': _reduce_mean(distance_to_road_edge_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    # }

    metametric = _compute_metametric(
        config, long_metrics_pb2.SimAgentMetrics(**likelihood_metrics)
    )
    # metametric_long = _compute_metametric_long(
    #     config, likelihood_metrics_long
    # )
    # CONSOLE.log(f'metametric: {metametric}')

    return long_metrics_pb2.SimAgentMetrics(
        scenario_id=scenario_rollouts.scenario_id,
        metametric=metametric,
        simulated_collision_rate=float(simulated_collision_rate.cpu().numpy()),
        simulated_offroad_rate=float(simulated_offroad_rate.cpu().numpy()),
        **likelihood_metrics,
    ), None
# dict(
#         scenario_id=scenario_rollouts.scenario_id,
#         metametric=metametric_long.unsqueeze(dim=0),
#         **likelihood_metrics_long,
#     )
    

def compute_scenario_metrics_for_bundle_judge(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    judge_model: torch.nn.Module,
    cache_agent_dist: Tuple[torch.Tensor, torch.Tensor],
    cache_lane_dist: Tuple[torch.Tensor, torch.Tensor],
    scenario_data,
    jit_metrics,
    scenario_tf,
    scenario_rollouts: ScenarioRollouts,
    log_features_path: Optional[dict] = None,
    latent_scenario_id_list: Optional[list] = None,
    log_distributions: LogDistributions = None,
    shift: int = 5,
    lw: float = 0.25,
    top_k: int = 10,
    feature_backend: str = 'waymax',
    scenario_log=None,
    feature_device: Optional[str] = None,
    feature_chunk_size: int = 16,
    **kwargs,
) -> Tuple[long_metrics_pb2.SimAgentMetrics, dict]: # type: ignore

    metric_device = torch.device(judge_model.device)

    features_fields = [field.name for field in dataclasses.fields(MetricFeatures)]
    features_fields.remove('object_id')
    features_fields.remove('average_displacement_error')

    # CONSOLE.log('[on yellow] Compute sim features [/]')
    sim_features = collections.defaultdict(list)
 

    # for simulate_trajectories in tqdm(scenario_rollouts.joint_scenes, leave=False, desc='rollouts ...'):  # n_rollout=1
    for simulate_trajectories in scenario_rollouts.joint_scenes:  # n_rollout=1 
        # before calculate the metric features, we first get judge_model's input first
        # we need to hack smart_data['agent']['valid_mask'] here for long-term setting, since the original valid_mask only for 91 timesteps
        # policy_data['agent']['valid_mask'] = simulate_trajectories.valid
        log_valid_mask = simulate_trajectories.valid
        # av_index = int(torch.where(policy_data['agent']['role'][...,0]==True)[0])
        # pred_type = policy_data['agent']['type']
        av_index = int(torch.where(simulate_trajectories.object_id==simulate_trajectories.av_id)[0])
        pred_type = simulate_trajectories.object_type
        # we use CURRENT_TIME_INDEX here instead of CURRENT_TIME_INDEX+1 since the judge model needs velocity information
        batch = policy_out2SD_in(simulate_trajectories.xy()[:,submission_specs.CURRENT_TIME_INDEX:], simulate_trajectories.heading[:,submission_specs.CURRENT_TIME_INDEX:], scenario_data, av_index, log_valid_mask ,pred_type, normalize=True, cfg_dataset=judge_model.cfg_dataset)
        if feature_backend == 'trajtok':
            if scenario_log is None:
                raise ValueError('scenario_log is required for the TrajTok backend')
            from src.rosettasim.eval.rte.trajtok import (
                compute_metric_features_trajtok,
            )

            rollout_features = compute_metric_features_trajtok(
                simulate_trajectories=simulate_trajectories,
                scenario_log=scenario_log,
                evaluate_agent_ids=None,
                device=feature_device or judge_model.device,
                shift=shift,
                agent_chunk_size=feature_chunk_size,
            )
        elif feature_backend == 'waymax':
            rollout_features = compute_metric_features_waymax(
                    jit_metrics=jit_metrics,
                    scenario_tf=scenario_tf,
                    simulate_trajectories=simulate_trajectories,
                    evaluate_agent_ids=None,
                    )
        else:
            raise ValueError(f'Unsupported RTE feature backend: {feature_backend}')
        for field in features_fields:
            sim_features[field].append(getattr(rollout_features, field))
    for field in features_fields:
        if sim_features[field][0] is not None:
            sim_features[field] = torch.concat(sim_features[field], dim=0)  # n_rollout for dim=0
            # if field in insert_related_fields:
            #     # first expand to 10HZ
            #      #! BUGFIX patch, the pred_state is in 2HZ, when dealing with window, you need to be 10HZ, after that, when cal metric, roll back to 2HZ
            #     sim_features[field] = token_expand(sim_features[field].unsqueeze(1), shift=5).squeeze(1)
                # # then truncate to match the original length after windowing
                # total_length = sim_features['valid'].shape[1]
                # sim_features[field] = token_truncate(sim_features[field], total_length=total_length, token_shift=5)

    sim_features = MetricFeatures(
        **sim_features, object_id=None, average_displacement_error=None
    )
    #! debug patch for placement feature valid mask
    ''' 
    by the def of tokenization the valid & state should be like 
    valid: 0 0 1 1 1 0 0
    state: 0 2 1 1 3 0 0
    but in placement metric the valid should be looks like
    valid: 0 1 1 1 1 0 0 
    to inclued the inserted step.
    '''
    valid_mask_patch = sim_features.valid.clone()
    first_valid_idx = torch.argmax(valid_mask_patch.int(), dim=1)  # [n_agent, ]
    lower_indices = torch.clamp(first_valid_idx-5, min=0)
    upper_indices = torch.clamp(first_valid_idx+1, max=valid_mask_patch.shape[1])
    # expand into 5 steps, as defined in tokenization
    indices = torch.arange(valid_mask_patch.shape[1], device=valid_mask_patch.device).unsqueeze(0)
    mask_patch = (indices >= lower_indices.unsqueeze(1)) & (indices < upper_indices.unsqueeze(1))
    valid_mask_patch = valid_mask_patch | mask_patch
    placement_valid_mask_patch = valid_mask_patch.unfold(
        1, WINDOWS_SIZE, shift
    ).to(metric_device)
    #! end debug patch for placememt feature valid mask
    # after unfold: linear_speed shape [n_agent, n_window, window_size],
    # num_placement shape [n_scenario=1, n_window, window_size]
    # sim_features = sim_features.to_cpu()
    flattened_sim_features = copy.deepcopy(sim_features)
    # import pdb; pdb.set_trace()
    sim_features = sim_features.unfold(size=WINDOWS_SIZE, step=shift)
    sim_features = sim_features.to_cuda(metric_device)
    flattened_sim_features = flattened_sim_features.to_cuda(metric_device)
    ## ! compute metrics for each window

    # There are something that doesn't need to be calculated for each window, such as indication
    sim_collision_indication = torch.any(
        torch.where(sim_features.valid, sim_features.collision_per_step, False),
        dim=2)[..., None]  # add a dummy time dimension
    sim_offroad_indication = torch.any(
        torch.where(sim_features.valid, sim_features.offroad_per_step , False),
        dim=2)[..., None]  # add a dummy time dimension
    

    
    (
        linear_speed_log_likelihood,
        angular_speed_log_likelihood,
        linear_accel_log_likelihood,
        angular_accel_log_likelihood,
        collision_score,
        distance_to_nearest_object_likelihood,
        ttc_log_likelihood,
        offroad_score,
        distance_to_road_edge_log_likelihood,
        num_placement_log_likelihood,
        num_removement_log_likelihood,
        distance_placement_log_likelihood,
        distance_removement_log_likelihood,
    ) = ([] for _ in range(13))
    
    num_windows = sim_features.linear_speed.shape[1]
    #! debug
    batch_exm = batch.copy()
    empty_idx = []
    for idx, item in enumerate(batch_exm):
        if item is None:
            # batch_exm[idx] = dummy_batch
            empty_idx.append(idx)
    batch_exm = list(filter(None, batch_exm)) # remove None elements
    
    # Chunking to avoid OOM
    chunk_size = 30
    agent_mu_list, lane_mu_list, agent_log_var_list, lane_log_var_list = [], [], [], []
    ag_batch_idx_list, lane_batch_idx_list = [], []

    for i in range(0, len(batch_exm), chunk_size):
        batch_chunk = batch_exm[i : i + chunk_size]
        batch_tensor = Batch.from_data_list(batch_chunk)
        if not getattr(judge_model, 'is_remote', False):
            batch_tensor = batch_tensor.to(judge_model.device)
        with torch.no_grad():
            agent_mu, lane_mu, agent_log_var, lane_log_var = judge_model.model.forward_encoder(
                batch_tensor, return_lane_embeddings=False, return_stats=True
            )
        agent_mu_list.append(agent_mu)
        lane_mu_list.append(lane_mu)
        agent_log_var_list.append(agent_log_var)
        lane_log_var_list.append(lane_log_var)
        ag_batch_idx_list.append(batch_tensor['agent']['batch'] + i)
        lane_batch_idx_list.append(batch_tensor['lane']['batch'] + i)

    agent_mu_full_seq = torch.cat(agent_mu_list, dim=0).to(judge_model.device)
    lane_mu_full_seq = torch.cat(lane_mu_list, dim=0).to(judge_model.device)
    agent_log_var_full_seq = torch.cat(agent_log_var_list, dim=0).to(judge_model.device)
    lane_log_var_full_seq = torch.cat(lane_log_var_list, dim=0).to(judge_model.device)
    
    ag_batch_idx = torch.cat(ag_batch_idx_list, dim=0).to(judge_model.device)
    lane_batch_idx = torch.cat(lane_batch_idx_list, dim=0).to(judge_model.device)

    # restore ag_batch_idx and lane_batch_idx into the original batch index
    for idx in empty_idx:
        ag_batch_idx[ag_batch_idx > idx] -=1
        lane_batch_idx[lane_batch_idx > idx] -=1
    slice_idx = torch.arange(len(batch_exm), device=judge_model.device) # (0, 1, ...., 299)
    
    #! end
    # loop over each window
    for win in range(num_windows):
        target_judge_batch_idx = slice_idx[win*shift: win*shift + WINDOWS_SIZE] # (0, .. WINDOWS_SIZE-1) for win=0 for example
        win_sim_features = sim_features.slice(win, win+1)
        win_sim_collision_indication = sim_collision_indication[:, win:win+1]
        win_sim_offroad_indication = sim_offroad_indication[:, win:win+1]

        window_batch = batch[win*shift: win*shift + WINDOWS_SIZE]
        window_batch = list(filter(None, window_batch)) # remove None elements
        if len(window_batch) == 0:
            # this window has no valid agent or map, we skip it
            sim_features.valid[:, win].fill_(False)
            # put dummy values here
            #! the following is comment if calc_distribution_distance for kinematics
            # linear_speed_log_likelihood.append(torch.zeros((sim_features.linear_speed.shape[0], 1, *sim_features.linear_speed.shape[2:]), device=sim_features.linear_speed.device))
            # angular_speed_log_likelihood.append(torch.zeros((sim_features.angular_speed.shape[0], 1, *sim_features.angular_speed.shape[2:]), device=sim_features.linear_speed.device))
            # linear_accel_log_likelihood.append(torch.zeros((sim_features.linear_acceleration.shape[0], 1, *sim_features.linear_acceleration.shape[2:]), device=sim_features.linear_speed.device))
            # angular_accel_log_likelihood.append(torch.zeros((sim_features.angular_acceleration.shape[0], 1, *sim_features.angular_acceleration.shape[2:]), device=sim_features.linear_speed.device))
            #! end the comment if calc_distribution_distance for kinematics

            distance_to_nearest_object_likelihood.append(torch.zeros((sim_features.distance_to_nearest_object.shape[0], 1, *sim_features.distance_to_nearest_object.shape[2:]), device=sim_features.linear_speed.device))
            ttc_log_likelihood.append(torch.zeros((sim_features.time_to_collision.shape[0], 1, *sim_features.time_to_collision.shape[2:]), device=sim_features.linear_speed.device))

            distance_to_road_edge_log_likelihood.append(torch.zeros((sim_features.distance_to_road_edge.shape[0], 1, *sim_features.distance_to_road_edge.shape[2:]), device=sim_features.linear_speed.device))

            distance_placement_log_likelihood.append(torch.zeros((sim_features.distance_placement.shape[0], 1, *sim_features.distance_placement.shape[2:]), device=sim_features.linear_speed.device))
            distance_removement_log_likelihood.append(torch.zeros((sim_features.distance_removement.shape[0], 1, *sim_features.distance_removement.shape[2:]), device=sim_features.linear_speed.device))
            #! newly added scaled metric, this is used for per-window detailed analysis
            scalar_score_dummy = torch.ones((1, 1, 2), device=sim_features.linear_speed.device)
            scalar_score_dummy *= -1
            collision_score.append(scalar_score_dummy)
            offroad_score.append(scalar_score_dummy)
            num_placement_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)
            num_removement_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)

            #! after rebuttal, if calc_distribution_distance for kinematics
            linear_speed_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)
            angular_speed_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)
            linear_accel_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)
            angular_accel_log_likelihood.append(scalar_score_dummy[...,-1].flatten()*0)
            #! end after rebuttal
            continue

        # window_batch_tensor = Batch.from_data_list(window_batch).to(judge_model.device)
        # with torch.no_grad():
        #     agent_mu_, lane_mu_, agent_log_var_, lane_log_var_ = judge_model.model.forward_encoder(window_batch_tensor, return_lane_embeddings=False, return_stats=True)
        # CONSOLE.print(f'[red] device check ag_batch_idx: {ag_batch_idx.device}, lane_batch_idx: {lane_batch_idx.device}, target_judge_batch_idx: {target_judge_batch_idx.device} [/red]')
        agent_seq_mask = (ag_batch_idx.unsqueeze(1) == target_judge_batch_idx.unsqueeze(0)).any(dim=1)  # [n_agent_in_full_seq, ]
        lane_seq_mask = (lane_batch_idx.unsqueeze(1) == target_judge_batch_idx.unsqueeze(0)).any(dim=1)  # [n_lane_in_full_seq, ]
        agent_mu = agent_mu_full_seq[agent_seq_mask]
        lane_mu = lane_mu_full_seq[lane_seq_mask]
        agent_log_var = agent_log_var_full_seq[agent_seq_mask]
        lane_log_var = lane_log_var_full_seq[lane_seq_mask]
        
        smart_agent_mu = agent_mu.mean(0, keepdim=True)
        smart_lane_mu = lane_mu.mean(0, keepdim=True)
        smart_agent_log_var = agent_log_var.mean(0, keepdim=True)
        smart_lane_log_var = lane_log_var.mean(0, keepdim=True)

        wassesrstein_dist_agent_matrix = wasserstein_distance_gaussian_matrix(
            smart_agent_mu, smart_agent_log_var,
            cache_agent_dist[0], cache_agent_dist[1]
        )
        wassesrstein_dist_lane_matrix = wasserstein_distance_gaussian_matrix(
            smart_lane_mu, smart_lane_log_var,
            cache_lane_dist[0], cache_lane_dist[1]
        )
        score = wassesrstein_dist_agent_matrix + lw * wassesrstein_dist_lane_matrix
        #! rebuttal, maskout top 80% of the score to avoid the distribution in pretrain mainfold.
        # LARGE_NUM=100000
        # top_80_mask = torch.topk(score, dim=1, k=int(score.shape[1]*0.8), largest=True).indices
        # score.scatter_(1, top_80_mask, -LARGE_NUM)
        #! end for rebuttal
        #! rebuttal, using ego L2 to retrieve top-k scenarios, as a comparison to judge model retrieval
        # ego_traj_RTE_bank = kwargs['ego_av_traj'] # (num_scene, 80, 2)
        # sim_traj = simulate_trajectories.xy()[av_index,11:] # (300, 2)
        # sim_traj_win = sim_traj[win*shift: win*shift + WINDOWS_SIZE] # (window_size, 2)
        # sim_traj_win_rel = sim_traj_win - sim_traj_win[0:1] # (window_size=80, 2)
        # sim_traj_win_rel = sim_traj_win_rel.unsqueeze(0).repeat(ego_traj_RTE_bank.shape[0], 1, 1) # (num_scene, window_size, 2)
        # score = torch.norm(ego_traj_RTE_bank - sim_traj_win_rel, dim=-1).mean(dim=1).unsqueeze(0) # (1, num_scene)
        #! end for rebuttal
        idx_agent_lane_list = torch.topk(score, dim=1, k=top_k, largest=False).indices[0].tolist()
        # id_list = [latent_scenario_id_list[id] for id in idx_agent_lane_list]
        # print(f'win {win}, idx_agent_lane_list_largestFalse_id: {id_list}')
        # id_list_2 = [latent_scenario_id_list[id] for id in idx_agent_lane_list_2]
        # print(f'win {win}, idx_agent_lane_list_largestTrue_id: {id_list_2}')
        # print(f'win {win}, current_id: {scenario_id}')

        # aggreate these top-k scenarios' log features
        def _load_one_log_feature(latent_id):
            retrieved_id = latent_scenario_id_list[latent_id]
            # return log_features_path[retrieved_id]
            with open(os.path.join(log_features_path, f'{retrieved_id}.pkl'), 'rb') as f:
                return load_pickle(f)

        # Load all features at once using list comprehension
        batch_log_features = [_load_one_log_feature(lid) for lid in idx_agent_lane_list]
        #! debug after rebuttal, what if you only use the same scene?
        # cur_scene_id = scenario_data['scenario_id']
        # with open(os.path.join(log_features_path, f'{cur_scene_id}.pkl'), 'rb') as f:
        #     current_scene_log_feature = pickle.load(f)
        # batch_log_features = [current_scene_log_feature]  # only use the same scene for debug
        #! end debug
        # Transpose list of objects to dict of lists
        total_features = {
            field: [getattr(f, field) for f in batch_log_features]
            for field in features_fields
        }

        features_info = dict()
        for field in features_fields:
            if total_features[field][0] is not None:
                total_features[field] = torch.concat(total_features[field], dim=0)  # n_retrieved for dim=0
                features_info[field] = total_features[field].shape
        window_total_features = MetricFeatures(**total_features, object_id=None, average_displacement_error=None)
        # print(f'win {win}, idx_agent_lane_list: {idx_agent_lane_list}')

        window_log_distribution = compute_window_log_distributions(config, window_total_features)

        # caculate the log likelihood for this window
        # ! kinematics-related metrics
        linear_speed_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='linear_speed',
            feature_config=config.linear_speed,
            sim_values=win_sim_features.linear_speed,
            log_distributions=window_log_distribution.linear_speed,
            calc_distribution_distance=True
        ))
        angular_speed_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='angular_speed',
            feature_config=config.angular_speed,
            sim_values=win_sim_features.angular_speed,
            log_distributions=window_log_distribution.angular_speed,
            calc_distribution_distance=True
        ))
        linear_accel_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='linear_acceleration',
            feature_config=config.linear_acceleration,
            sim_values=win_sim_features.linear_acceleration,
            log_distributions=window_log_distribution.linear_acceleration,
            calc_distribution_distance=True
        ))
        angular_accel_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='angular_acceleration',
            feature_config=config.angular_acceleration,
            sim_values=win_sim_features.angular_acceleration,
            log_distributions=window_log_distribution.angular_acceleration,
            calc_distribution_distance=True
        ))
        # ! interactive-related metrics 
        # ! TODO: should this be bernoulli? Then whats' the difference?
        collision_score.append(log_likelihood_estimate_timeseries(
            field='collision_indication',
            feature_config=config.collision_indication,
            sim_values=win_sim_collision_indication,
            log_distributions=window_log_distribution.collision_indication,
            estimate_method='bernoulli',
            js_for_bernoulli=True,
        ))

        distance_to_nearest_object_likelihood.append(log_likelihood_estimate_timeseries(
            field='distance_to_nearest_object',
            feature_config=config.distance_to_nearest_object,
            sim_values=win_sim_features.distance_to_nearest_object,
            log_distributions=window_log_distribution.distance_to_nearest_object,
        ))
        ttc_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='time_to_collision',
            feature_config=config.time_to_collision,
            sim_values=win_sim_features.time_to_collision,
            log_distributions=window_log_distribution.time_to_collision,
        ))
        # ! placement-related metrics 
        num_placement_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='num_placement',
            feature_config=config.num_placement,
            sim_values=win_sim_features.num_placement.float(),
            log_distributions=log_distributions.num_placement,
            calc_distribution_distance=True
        ))
        num_removement_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='num_removement',
            feature_config=config.num_removement,
            sim_values=win_sim_features.num_removement.float(),
            log_distributions=log_distributions.num_removement,
            calc_distribution_distance=True
        ))
        distance_placement_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='distance_placement',
            feature_config=config.distance_placement,
            sim_values=win_sim_features.distance_placement,
            log_distributions=log_distributions.distance_placement,
        ))
        distance_removement_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='distance_removement',
            feature_config=config.distance_removement,
            sim_values=win_sim_features.distance_removement,
            log_distributions=log_distributions.distance_removement,
        ))
        # ! map-related metrics
        offroad_score.append(log_likelihood_estimate_timeseries(
            field='offroad_indication',
            feature_config=config.offroad_indication,
            sim_values=win_sim_offroad_indication,
            log_distributions=window_log_distribution.offroad_indication,
            estimate_method='bernoulli',
            js_for_bernoulli=True
        ))
        distance_to_road_edge_log_likelihood.append(log_likelihood_estimate_timeseries(
            field='distance_to_road_edge',
            feature_config=config.distance_to_road_edge,
            sim_values=win_sim_features.distance_to_road_edge,
            log_distributions=window_log_distribution.distance_to_road_edge,
        ))
        
    # linear_speed_log_likelihood = torch.cat(linear_speed_log_likelihood, dim=1)
    # angular_speed_log_likelihood = torch.cat(angular_speed_log_likelihood, dim=1)
    # linear_accel_log_likelihood = torch.cat(linear_accel_log_likelihood, dim=1)
    # angular_accel_log_likelihood = torch.cat(angular_accel_log_likelihood, dim=1)
    #! after rebuttal, if calc_distribution_distance for kinematics
    linear_speed_log_likelihood = torch.cat(linear_speed_log_likelihood)
    angular_speed_log_likelihood = torch.cat(angular_speed_log_likelihood)
    linear_accel_log_likelihood = torch.cat(linear_accel_log_likelihood)
    angular_accel_log_likelihood = torch.cat(angular_accel_log_likelihood)
    #! end
    try:
        collision_score = torch.cat(collision_score, dim=1)
    except:
        import pdb; pdb.set_trace()
    distance_to_nearest_object_likelihood = torch.cat(distance_to_nearest_object_likelihood, dim=1)
    ttc_log_likelihood = torch.cat(ttc_log_likelihood, dim=1)
    offroad_score = torch.cat(offroad_score, dim=1)
    distance_to_road_edge_log_likelihood = torch.cat(distance_to_road_edge_log_likelihood, dim=1)
    num_placement_log_likelihood = torch.cat(num_placement_log_likelihood)
    num_removement_log_likelihood = torch.cat(num_removement_log_likelihood)
    distance_placement_log_likelihood = torch.cat(distance_placement_log_likelihood, dim=1)
    distance_removement_log_likelihood = torch.cat(distance_removement_log_likelihood, dim=1)

    speed_validity, acceleration_validity = (
        trajectory_features.compute_kinematic_validity(flattened_sim_features.valid)
    )

    speed_validity = sim_features.valid & speed_validity.unfold(1, size=WINDOWS_SIZE, step=shift)
    acceleration_validity = sim_features.valid & acceleration_validity.unfold(1, size=WINDOWS_SIZE, step=shift)
    distance_to_objects_valid = sim_features.valid & (
        (sim_features.distance_to_nearest_object >= config.distance_to_nearest_object.histogram.min_val) &
        (sim_features.distance_to_nearest_object <= config.distance_to_nearest_object.histogram.max_val)
    )
    # linear_speed_likelihood = torch.exp(_reduce_average_with_validity(
    #     linear_speed_log_likelihood, speed_validity))
    # angular_speed_likelihood = torch.exp(_reduce_average_with_validity(
    #     angular_speed_log_likelihood, speed_validity))
    # linear_accel_likelihood = torch.exp(_reduce_average_with_validity(
    #     linear_accel_log_likelihood, acceleration_validity))
    # angular_accel_likelihood = torch.exp(_reduce_average_with_validity(
    #     angular_accel_log_likelihood, acceleration_validity))
    #! after rebuttal, if calc_distribution_distance for kinematics
    speed_validity = linear_speed_log_likelihood != 0
    acceleration_validity = linear_accel_log_likelihood != 0
    linear_speed_likelihood = _reduce_average_with_validity(
        linear_speed_log_likelihood, speed_validity)
    angular_speed_likelihood = _reduce_average_with_validity(
        angular_speed_log_likelihood, speed_validity)
    linear_accel_likelihood = _reduce_average_with_validity(
        linear_accel_log_likelihood, acceleration_validity)
    angular_accel_likelihood = _reduce_average_with_validity(
        angular_accel_log_likelihood, acceleration_validity)
    #! end
    
    col_valid_mask = collision_score != -1
    off_road_valid_mask = offroad_score != -1
    num_placement_valid_mask = num_placement_log_likelihood != 0
    num_removement_valid_mask = num_removement_log_likelihood != 0
    collision_likelihood = torch.exp(_reduce_average_with_validity(
        collision_score[...,0], col_valid_mask[...,0]))
    Js = _reduce_average_with_validity(
        collision_score[...,1], col_valid_mask[...,1])
    collision_likelihood = (Js + collision_likelihood)/2
    collision_score = (torch.exp(collision_score[...,0]) + collision_score[...,1])/2
    collision_score[col_valid_mask[...,0]==False] = 0 # (1,1)
    
    distance_to_nearest_object_likelihood = torch.exp(_reduce_average_with_validity(
        distance_to_nearest_object_likelihood, distance_to_objects_valid))
    ttc_likelihood = torch.exp(_reduce_average_with_validity(
        ttc_log_likelihood, sim_features.valid))
    
    offroad_likelihood = torch.exp(_reduce_average_with_validity(
        offroad_score[...,0], off_road_valid_mask[...,0]))
    Js = _reduce_average_with_validity(
        offroad_score[...,1], off_road_valid_mask[...,1])
    offroad_likelihood = (Js + offroad_likelihood)/2
    offroad_score = (torch.exp(offroad_score[...,0]) + offroad_score[...,1])/2
    offroad_score[off_road_valid_mask[...,0]==False] = 0

    distance_to_road_edge_validity = sim_features.valid & (
        (sim_features.distance_to_road_edge > config.distance_to_road_edge.histogram.min_val) &
        (sim_features.distance_to_road_edge < config.distance_to_road_edge.histogram.max_val)
    )
    distance_to_road_edge_likelihood = torch.exp(_reduce_average_with_validity(
        distance_to_road_edge_log_likelihood, distance_to_road_edge_validity))
    
    # num_placement_likelihood = torch.exp(torch.mean(num_placement_log_likelihood))
    # num_removement_likelihood = torch.exp(torch.mean(num_removement_log_likelihood))
    # num_placement_likelihood = torch.mean(num_placement_log_likelihood)
    # num_removement_likelihood = torch.mean(num_removement_log_likelihood)
    num_placement_likelihood = _reduce_average_with_validity(
        num_placement_log_likelihood, num_placement_valid_mask)
    num_removement_likelihood = _reduce_average_with_validity(
        num_removement_log_likelihood, num_removement_valid_mask)

    distance_placement_validity = placement_valid_mask_patch.unfold(-1, shift, shift)[..., 0] & (
        (sim_features.distance_placement > config.distance_placement.histogram.min_val) &
        (sim_features.distance_placement < config.distance_placement.histogram.max_val)
    )
    distance_placement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_placement_log_likelihood, distance_placement_validity))    
    distance_removement_validity = sim_features.valid.unfold(-1, shift, shift)[..., 0] & (
        (sim_features.distance_removement > config.distance_removement.histogram.min_val) &
        (sim_features.distance_removement < config.distance_removement.histogram.max_val)
    )    
    distance_removement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_removement_log_likelihood, distance_removement_validity))
    # ==== Simulated collision and offroad rates ====

    simulated_collision_rate = torch.sum(
        sim_collision_indication.long()
    ) / torch.sum(torch.ones_like(sim_collision_indication).long())
    
    simulated_offroad_rate = torch.sum(
        sim_offroad_indication.long()
    ) / torch.sum(torch.ones_like(sim_offroad_indication).long())

        # ==== Meta metric ====
    likelihood_metrics = {
        'linear_speed_likelihood': float(_reduce_mean(linear_speed_likelihood.cpu()).numpy()),
        'linear_acceleration_likelihood': float(_reduce_mean(linear_accel_likelihood.cpu()).numpy()),
        'angular_speed_likelihood': float(_reduce_mean(angular_speed_likelihood.cpu()).numpy()),
        'angular_acceleration_likelihood': float(_reduce_mean(angular_accel_likelihood.cpu()).numpy()),
        'distance_to_nearest_object_likelihood': float(_reduce_mean(distance_to_nearest_object_likelihood.cpu()).numpy()),
        'collision_indication_likelihood': float(_reduce_mean(collision_likelihood.cpu()).numpy()),
        'time_to_collision_likelihood': float(_reduce_mean(ttc_likelihood.cpu()).numpy()),
        'num_placement_likelihood': float(_reduce_mean(num_placement_likelihood.cpu()).numpy()),
        'num_removement_likelihood': float(_reduce_mean(num_removement_likelihood.cpu()).numpy()),
        'distance_placement_likelihood': float(_reduce_mean(distance_placement_likelihood.cpu()).numpy()),
        'distance_removement_likelihood': float(_reduce_mean(distance_removement_likelihood.cpu()).numpy()),
        # newly added map
        'offroad_indication_likelihood': float(_reduce_mean(offroad_likelihood.cpu()).numpy()),
        'distance_to_road_edge_likelihood': float(_reduce_mean(distance_to_road_edge_likelihood.cpu()).numpy()),
    }

    likelihood_metrics_long = {
        # 'linear_speed_likelihood': _reduce_mean(linear_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        # 'linear_acceleration_likelihood': _reduce_mean(linear_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        # 'angular_speed_likelihood': _reduce_mean(angular_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        # 'angular_acceleration_likelihood': _reduce_mean(angular_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        #! after rebuttal, if calc_distribution_distance for kinematics
        'linear_speed_likelihood': linear_speed_log_likelihood.cpu().unsqueeze(0),
        'linear_acceleration_likelihood': linear_accel_log_likelihood.cpu().unsqueeze(0),
        'angular_speed_likelihood': angular_speed_log_likelihood.cpu().unsqueeze(0),
        'angular_acceleration_likelihood': angular_accel_log_likelihood.cpu().unsqueeze(0),
        #! end
        'distance_to_nearest_object_likelihood': _reduce_mean(distance_to_nearest_object_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'collision_indication_likelihood': collision_score.cpu(),
        'time_to_collision_likelihood': _reduce_mean(ttc_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'num_placement_likelihood': num_placement_log_likelihood.cpu().unsqueeze(0),
        'num_removement_likelihood': num_removement_log_likelihood.cpu().unsqueeze(0),
        'distance_placement_likelihood': _reduce_mean(distance_placement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'distance_removement_likelihood': _reduce_mean(distance_removement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        # newly added map
        'offroad_indication_likelihood': offroad_score.cpu(),
        'distance_to_road_edge_likelihood': _reduce_mean(distance_to_road_edge_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    }

    metametric = _compute_metametric(
        config, long_metrics_pb2.SimAgentMetrics(**likelihood_metrics)
    )
    metametric_long = _compute_metametric_long(
        config, likelihood_metrics_long
    )
    # CONSOLE.log(f'metametric: {metametric_long}')
    return long_metrics_pb2.SimAgentMetrics(
        scenario_id=scenario_rollouts.scenario_id,
        metametric=metametric,
        simulated_collision_rate=float(simulated_collision_rate.cpu().numpy()),
        simulated_offroad_rate=float(simulated_offroad_rate.cpu().numpy()),
        **likelihood_metrics,
    ), dict(
        scenario_id=scenario_rollouts.scenario_id,
        metametric=metametric_long.unsqueeze(dim=0),
        **likelihood_metrics_long,
    )
    
