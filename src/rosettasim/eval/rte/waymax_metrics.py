
import jax
from jax import numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymo_open_dataset.utils.sim_agents import submission_specs
from typing import Tuple
import math
from src.rosettasim.metrics import geometry_jax as geometry_utils_jax
from waymax.utils.geometry import compute_distance_to_nearest_object
from waymax.metrics.roadgraph import compute_signed_distance_to_nearest_road_edge_point

EXTREMELY_LARGE_DISTANCE = 1e10
COLLISION_DISTANCE_THRESHOLD = 0.0
CORNER_ROUNDING_FACTOR = 0.7
MAX_HEADING_DIFF = math.radians(75.0)
MAX_HEADING_DIFF_FOR_SMALL_OVERLAP = math.radians(10.0)
SMALL_OVERLAP_THRESHOLD = 0.5
MAXIMUM_TIME_TO_COLLISION = 5.0



class WOSACKinematicMetric(abstract_metric.AbstractMetric):
    '''
    'linear_speed'
    'linear_acceleration'
    'angular_speed'
    'angular_acceleration'
    '''    
    @jax.named_scope('WOSACKinematicMetric.compute')
    def compute(
        self, simulator_state: datatypes.SimulatorState
    ) -> Tuple[abstract_metric.MetricResult, abstract_metric.MetricResult, abstract_metric.MetricResult, abstract_metric.MetricResult]:
        """Computes the linear speed metric.
    
        Args:
        simulator_state: The overall simulator state.
    
        Returns:
        A MetricResult containing the linear speed value and validity mask.
        """
        # evaluated_object_mask = simulator_state.object_metadata.is_modeled 
        # Shape (128, 91)
        linear_speed, linear_accel, angular_speed, angular_accel = self.compute_kinematic_features(simulator_state.sim_trajectory, submission_specs.STEP_DURATION_SECONDS)
                
        valid = jnp.ones_like(linear_speed, dtype=jnp.bool_)
        return (
            abstract_metric.MetricResult.create_and_validate(linear_speed, valid),
            abstract_metric.MetricResult.create_and_validate(linear_accel, valid),
            abstract_metric.MetricResult.create_and_validate(angular_speed, valid),
            abstract_metric.MetricResult.create_and_validate(angular_accel, valid),
        )


    def central_diff(self, t: jnp.ndarray, pad_value: float) -> jnp.ndarray:
        pad_shape = (*t.shape[:-1], 1)
        pad_tensor = jnp.full(pad_shape, pad_value, dtype=t.dtype)
        diff_t = (t[..., 2:] - t[..., :-2]) / 2
        return jnp.concatenate([pad_tensor, diff_t, pad_tensor], axis=-1)

    def _wrap_angle(self, angle: jnp.ndarray) -> jnp.ndarray:
        return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


    def compute_kinematic_features(self, traj: datatypes.Trajectory, seconds_per_step: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        '''Compute kinematic features: linear speed, linear acceleration, angular speed, angular acceleration.
        '''
        dpos = self.central_diff(jnp.stack([traj.x, traj.y, traj.z], axis=0), pad_value=jnp.nan)
        linear_speed = jnp.linalg.norm(dpos, ord=2, axis=0) / seconds_per_step
        linear_accel = self.central_diff(linear_speed, pad_value=jnp.nan) / seconds_per_step
        dh_step = self._wrap_angle(self.central_diff(traj.yaw, pad_value=jnp.nan) * 2) / 2
        dh = dh_step / seconds_per_step
        d2h_step = self._wrap_angle(self.central_diff(dh_step, pad_value=jnp.nan) * 2) / 2
        d2h = d2h_step / (seconds_per_step ** 2)
        return linear_speed, linear_accel, dh, d2h

# !This is for Interaction metrics

class WOSACDistanceToNearestObjectMetric(abstract_metric.AbstractMetric):
    '''
    'distance_to_nearest_object'
    '''    
    @jax.named_scope('WOSACDistanceToNearestObjectMetric.compute')
    def compute(
        self, simulator_state: datatypes.SimulatorState
    ) -> abstract_metric.MetricResult:
        """Computes the distance to nearest object metric.
    
        Args:
        simulator_state: The overall simulator state.
    
        Returns:
        A MetricResult containing the distance to nearest object value and validity mask.
        """
        # slice the trajectory to get rid the of the first 11 frames
        # evaluated_object_mask = simulator_state.object_metadata.is_modeled #(num_objects,)
        distance_to_nearest_object = compute_distance_to_nearest_object(simulator_state.sim_trajectory, CORNER_ROUNDING_FACTOR) # (num_objects, num_objects, num_timesteps)

        # start_idx = submission_specs.CURRENT_TIME_INDEX + 1
        # length = simulator_state.timestep - submission_specs.CURRENT_TIME_INDEX - 1
        # Shape (128, 91)
        # distance_to_nearest_object = datatypes.dynamic_slice(distance_to_nearest_object,start_idx,length,axis=-1)

        valid = jnp.ones_like(distance_to_nearest_object, dtype=jnp.bool_)
        return abstract_metric.MetricResult.create_and_validate(distance_to_nearest_object, valid)
    
class WOSATTcMetric(abstract_metric.AbstractMetric):
    '''
    'time_to_collision'
    '''    
    @jax.named_scope('WOSATTcMetric.compute')
    def compute(
        self, simulator_state: datatypes.SimulatorState
    ) -> abstract_metric.MetricResult:
        """Computes the time to collision metric.
    
        Args:
        simulator_state: The overall simulator state.
    
        Returns:
        (num_valid_agents)
        A MetricResult containing the time to collision value and validity mask.
        """
        # start_idx = submission_specs.CURRENT_TIME_INDEX + 1
        # length = simulator_state.timestep - submission_specs.CURRENT_TIME_INDEX - 1
        # evaluated_object_mask = simulator_state.object_metadata.is_modeled #(num_objects,)
        
        # You have to do this concetely on jax.jit
        # evaluated_object_mask = jnp.ones_like(simulator_state.object_metadata.is_modeled, dtype=jnp.bool_)
        
        # Shape (128, 91)
        time_to_collision = self.compute_time_to_collision(simulator_state.sim_trajectory) # (num_objects, num_timesteps)
        # 
        # time_to_collision = datatypes.dynamic_slice(time_to_collision,start_idx,length,axis=-1)

        valid = jnp.ones_like(time_to_collision, dtype=jnp.bool_)
        
        return abstract_metric.MetricResult.create_and_validate(time_to_collision, valid)
    def _get_object_following_mask(self,
        longitudinal_distance: jnp.ndarray,
        lateral_overlap: jnp.ndarray,
        yaw_diff: jnp.ndarray,
    ) -> jnp.ndarray:
        """Checks whether objects satisfy criteria for following another object.

        An object on which the criteria are applied is called "ego object" in this
        function to disambiguate it from the other objects acting as obstacles.

        An "ego" object is considered to be following another object if they satisfy
        conditions on the longitudinal distance, lateral overlap, and yaw alignment
        between them.

        Args:
            longitudinal_distance: A float Tensor with shape (batch_dim, num_egos,
            num_others) containing longitudinal distances from the back side of each
            ego box to every other box.
            lateral_overlap: A float Tensor with shape (batch_dim, num_egos, num_others)
            containing lateral overlaps of other boxes over the trails of ego boxes.
            yaw_diff: A float Tensor with shape (batch_dim, num_egos, num_others)
            containing absolute yaw differences between egos and other boxes.

        Returns:
            A boolean Tensor with shape (batch_dim, num_egos, num_others) indicating for
            each ego box if it is following the other boxes.
        """
        # Check object is ahead of the ego box's front.
        valid_mask = longitudinal_distance > 0.0

        # Check alignment.
        valid_mask = jnp.logical_and(valid_mask, yaw_diff <= MAX_HEADING_DIFF)

        # Check object is directly ahead of the ego box.
        valid_mask = jnp.logical_and(valid_mask, lateral_overlap < 0.0)

        # Check strict alignment if the overlap is small.
        # `lateral_overlap` is a signed penetration distance: it is negative when the
        # boxes have an actual lateral overlap.
        return jnp.logical_and(
            valid_mask,
            jnp.logical_or(
                lateral_overlap < -SMALL_OVERLAP_THRESHOLD,
                yaw_diff <= MAX_HEADING_DIFF_FOR_SMALL_OVERLAP,
            ),
        )
    
    def compute_time_to_collision(self, 
                                  traj: datatypes.Trajectory)->jnp.ndarray:
        speed = traj.speed  # (num_objects, num_steps)

        boxes = jnp.stack([traj.x, traj.y, traj.length, traj.width, traj.yaw, speed], axis=-1)
        boxes = boxes.transpose(1, 0, 2)  # (num_steps, num_objects, 6)
        valid = traj.valid.transpose(1, 0)
        
        eval_boxes = boxes
        # For split sizes [2, 2, 1, 1], the JAX split indices are [2, 4, 5]
        split_indices = [2, 4, 5]

        # JAX version
        ego_xy, ego_sizes, ego_yaw, ego_speed = jnp.split(eval_boxes, split_indices, axis=-1)
        other_xy, other_sizes, other_yaw, _ = jnp.split(boxes, split_indices, axis=-1)
        # ego_xy, ego_sizes, ego_yaw, ego_speed = jnp.split(eval_boxes,[2,2,1,1], axis=-1)
        # other_xy, other_sizes, other_yaw, _ = jnp.split(boxes,[2,2,1,1], axis=-1)

        yaw_diff = jnp.abs(other_yaw[:, None] - ego_yaw[:, :, None])
        yaw_diff_cos = jnp.cos(yaw_diff)
        yaw_diff_sin = jnp.sin(yaw_diff)

        other_long_offset = geometry_utils_jax.dot_product_2d(
            other_sizes[:, None] / 2.0, jnp.abs(jnp.concatenate([yaw_diff_cos, yaw_diff_sin], axis=-1))
        )
        other_lat_offset = geometry_utils_jax.dot_product_2d(
            other_sizes[:, None] / 2.0, jnp.abs(jnp.concatenate([yaw_diff_sin, yaw_diff_cos], axis=-1))
        )
        other_relative_xy = geometry_utils_jax.rotate_2d_points(
            (other_xy[:, None] - ego_xy[:, :, None]), -ego_yaw
        )  
        long_distance = (
            other_relative_xy[..., 0] - ego_sizes[:, :, None, 0] / 2.0 - other_long_offset
        )
        lat_distance = jnp.abs(other_relative_xy[..., 1]) - ego_sizes[:, :, None, 1] / 2.0 - other_lat_offset

        following_mask = self._get_object_following_mask(
            long_distance, lat_distance, yaw_diff[..., 0]
        )
        valid_mask = valid[:, None] & following_mask

        masked_long_distance = (
            long_distance + (1.0 - valid_mask.astype(jnp.float32)) * EXTREMELY_LARGE_DISTANCE
        )

        box_ahead_index = jnp.argmin(masked_long_distance, axis=-1)
        distance_to_box_ahead = jnp.take_along_axis(
            masked_long_distance, box_ahead_index[..., None], axis=-1
        )[..., 0]

        speed_broadcasted = jnp.broadcast_to(
            speed.T[:, None, :], masked_long_distance.shape
        )
        speed_of_box_ahead = jnp.take_along_axis(
            speed_broadcasted, box_ahead_index[..., None], axis=-1
        )[..., 0]

        rel_speed = ego_speed[..., 0] - speed_of_box_ahead
        time_to_collision = jnp.where(
            rel_speed > 0.0,
            jnp.minimum(distance_to_box_ahead / rel_speed,
                          MAXIMUM_TIME_TO_COLLISION),  # the float will be broadcasted automatically
            MAXIMUM_TIME_TO_COLLISION,
        )
        return time_to_collision.T


# ! This is for Map metrics
class WOSADistanceToRoadEdgeMetric(abstract_metric.AbstractMetric):
    @jax.named_scope('WOSADistanceToRoadEdgeMetric.compute')
    def compute(
        self, simulator_state: datatypes.SimulatorState
    )->abstract_metric.MetricResult:
        """Computes the distance to road edge metric.
    
        Args:
        simulator_state: The overall simulator state.
    
        Returns:
        A MetricResult containing the distance to road edge value and validity mask.
        """
        # start_idx = submission_specs.CURRENT_TIME_INDEX + 1
        # length = simulator_state.timestep - submission_specs.CURRENT_TIME_INDEX - 1
        # evaluated_object_mask = simulator_state.object_metadata.is_modeled #(num_objects,)
        
        traj = simulator_state.sim_trajectory

        # slice the trajectory to get rid the of the first 11 frames
        bbox_corners = traj.bbox_corners  # (..., num_objects, num_timesteps, 4, 3)

        # add Z dimension from the current center
        # Shape: (..., num_objects, num_timesteps, 1, 1).
        z = jnp.ones_like(bbox_corners[...,0:1]) * traj.z[..., jnp.newaxis,jnp.newaxis]
        # (..., num_objects, num_timesteps, 4, 3)
        bbox_corners = jnp.concatenate((bbox_corners, z), axis=-1)

        shape_prefix = bbox_corners.shape[:-4]
        num_agents, num_timesteps ,num_points, dim = bbox_corners.shape[-4:]

        # shape: (..., num_objects * num_timesteps *num_corners, 3)
        bbox_corners = jnp.reshape(
            bbox_corners, (*shape_prefix, num_agents * num_timesteps *num_points, dim)
        )
        # Here we compute the signed distance between the given trajectory and the
        # roadgraph points. The shape prefix represents a set of batch dimensions
        # denoted above as (...). Here we call a set of nested vmaps for each of the
        # batch dimensions in the shape prefix to allow for more flexible parallelism.
        compute_fn = compute_signed_distance_to_nearest_road_edge_point
        for _ in shape_prefix:
            compute_fn = jax.vmap(compute_fn)
        # Shape: (..., num_objects * num_timesteps * num_corners=4)
        distances = compute_fn(bbox_corners, simulator_state.roadgraph_points)
        # Shape: ( ..., num_objects, num_timesteps,num_corners=4)
        corner_point_distance = jnp.reshape(
            distances, (*shape_prefix, num_agents, num_timesteps, num_points)
        )

        distance_to_road_edge = corner_point_distance.min(axis=-1)
        valid = jnp.ones_like(distance_to_road_edge, dtype=jnp.bool_)
        
        return abstract_metric.MetricResult.create_and_validate(
            distance_to_road_edge, valid
        )
class WOSAADEMetric(abstract_metric.AbstractMetric):
    @jax.named_scope('WOSAADEMetric.compute')
    def compute(
        self, simulator_state: datatypes.SimulatorState
    )->abstract_metric.MetricResult:
        """Computes the ADE metric.
    
        Args:
        simulator_state: The overall simulator state.
    
        Returns:
        A MetricResult containing the ADE value and validity mask.
        """
        traj = simulator_state.sim_trajectory.xyz
        log = simulator_state.log_trajectory.xyz
        ade = jnp.linalg.norm(traj-log, ord=2, axis=-1)
        valid = jnp.ones_like(ade, dtype=jnp.bool_)
        
        return abstract_metric.MetricResult.create_and_validate(
            ade, valid
        )

