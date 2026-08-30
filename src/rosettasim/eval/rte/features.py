# ! Metrics Calculation
import os
import torch
import collections
import dataclasses
import fnmatch
import json
import pandas as pd
import pickle
import copy
import multiprocessing
from torch_geometric.utils import degree
from functools import partial
from dataclasses import dataclass, field
from tqdm import tqdm
from argparse import ArgumentParser
from torch import Tensor
from typing import Optional, Sequence, List, Dict, Tuple
from waymo_open_dataset.utils.sim_agents import submission_specs

from src.rosettasim.utils import CONSOLE
from src.rosettasim.eval.rte.dataset import WaymoTargetBuilder
from src.rosettasim.eval.rte.preprocess import TokenProcessor, SHIFT, AGENT_STATE
from src.rosettasim.metrics import interaction as interact_features
from src.rosettasim.metrics import map as map_features
from src.rosettasim.metrics import placement as placement_features
from src.rosettasim.metrics import trajectory as trajectory_features
from src.rosettasim.eval.rte.protos import scenario_pb2, long_metrics_pb2
from src.rosettasim.eval.rte.pickle_compat import load_pickle

def configure_metric_shift(shift: int) -> None:
    if shift <= 0:
        raise ValueError(f'shift must be positive, got {shift}')
    global SHIFT
    SHIFT = shift


_METRIC_FIELD_NAMES_BY_BUCKET = {
    'kinematic': [
        'linear_speed', 'linear_acceleration',
        'angular_speed', 'angular_acceleration',
    ],
    'interactive': [
        'distance_to_nearest_object', 'collision_indication',
        'time_to_collision',
    ],
    'map_based': [
        'distance_to_road_edge', 'offroad_indication'
    ],
    'placement_based': [
        'num_placement', 'num_removement',
        'distance_placement', 'distance_removement',
    ]
}
_METRIC_FIELD_NAMES = (
    _METRIC_FIELD_NAMES_BY_BUCKET['kinematic'] +
    _METRIC_FIELD_NAMES_BY_BUCKET['interactive'] +
    _METRIC_FIELD_NAMES_BY_BUCKET['map_based'] +
    _METRIC_FIELD_NAMES_BY_BUCKET['placement_based']
)

WINDOWS_SIZE = submission_specs.N_SIMULATION_STEPS
# submission_specs.N_SIMULATION_STEPS
""" Help Functions """

def _arg_gather(tensor: Tensor, reference_tensor: Tensor) -> Tensor:
    """Finds corresponding indices in `tensor` for each element in `reference_tensor`.

    Args:
        tensor: A 1D tensor without repetitions.
        reference_tensor: A 1D tensor containing items from `tensor`.

    Returns:
        A tensor of indices such that `tensor[indices] == reference_tensor`.
    """
    assert tensor.ndim == 1, "tensor must be 1D"
    assert reference_tensor.ndim == 1, "reference_tensor must be 1D"
    
    # Create the comparison matrix
    bit_mask = tensor[None, :] == reference_tensor[:, None]  # Shape: [len(reference_tensor), len(tensor)]
    
    # Count the matches along `tensor` dimension
    bit_mask_sum = bit_mask.int().sum(dim=1)
    
    if (bit_mask_sum < 1).any():
        raise ValueError(
            'Some items in `reference_tensor` are missing from `tensor`: '
            f'\n{reference_tensor} \nvs. \n{tensor}.'
        )
    
    if (bit_mask_sum > 1).any():
        raise ValueError('Some items in `tensor` are repeated.')
    
    # Compute indices
    indices = torch.matmul(bit_mask.int(), torch.arange(tensor.shape[0], dtype=torch.int32))
    return indices


def is_valid_sim_agent(track: scenario_pb2.Track) -> bool: # type: ignore
    """Checks if the object needs to be resimulated as a sim agent.

    For the Sim Agents challenge, every object that is valid at the
    `current_time_index` step (here hardcoded to 10) needs to be resimulated.

    Args:
    track: A track proto for a single object.

    Returns:
    A boolean flag, True if the object needs to be resimulated, False otherwise.
    """
    return track.states[submission_specs.CURRENT_TIME_INDEX].valid


def get_sim_agent_ids(
    scenario: scenario_pb2.Scenario) -> Sequence[int]: # type: ignore
    """Returns the list of object IDs that needs to be resimulated.

    Internally calls `is_valid_sim_agent` to verify the simulation criteria,
    i.e. is the object valid at `current_time_index`.

    Args:
    scenario: The Scenario proto containing the data.

    Returns:
    A list of int IDs, containing all the objects that need to be simulated.
    """
    object_ids = []
    for track in scenario.tracks:
        if is_valid_sim_agent(track):
            object_ids.append(track.id)
    return object_ids



""" Base Data Classes s"""

@dataclass(frozen=True)
class ObjectTrajectories:

    x: Tensor
    y: Tensor
    z: Tensor
    heading: Tensor
    length: Tensor
    width: Tensor
    height: Tensor
    valid: Tensor
    object_id: Tensor
    object_type: Tensor

    state: Optional[Tensor] = None
    token_pos: Optional[Tensor] = None
    token_heading: Optional[Tensor] = None
    token_valid: Optional[Tensor] = None
    processed_object_id: Optional[Tensor] = None
    av_id: Optional[int] = None
    processed_av_id: Optional[int] = None
    def xy(self):
        return torch.stack((self.x, self.y), dim=-1)
    def to_numpy(self):
        return ObjectTrajectories(
            x=self.x.cpu().numpy(),
            y=self.y.cpu().numpy(),
            z=self.z.cpu().numpy(),
            heading=self.heading.cpu().numpy(),
            length=self.length.cpu().numpy(),
            width=self.width.cpu().numpy(),
            height=self.height.cpu().numpy(),
            valid=self.valid.cpu().numpy(),
            object_id=self.object_id.cpu().numpy(),
            object_type=self.object_type.cpu().numpy(),

            # these properties can only come from processed file
            state=self.state.cpu().numpy() if self.state is not None else None,
            token_pos=self.token_pos.cpu().numpy() if self.token_pos is not None else None,
            token_heading=self.token_heading.cpu().numpy() if self.token_heading is not None else None,
            token_valid=self.token_valid.cpu().numpy() if self.token_valid is not None else None,
            processed_object_id=self.processed_object_id.cpu().numpy() if self.processed_object_id is not None else None,
            av_id=self.av_id,
            processed_av_id=self.processed_av_id,
        )
    def slice_time(self, start_index: int = 0, end_index: Optional[int] = None):
        return ObjectTrajectories(
            x=self.x[..., start_index:end_index],
            y=self.y[..., start_index:end_index],
            z=self.z[..., start_index:end_index],
            heading=self.heading[..., start_index:end_index],
            length=self.length[..., start_index:end_index],
            width=self.width[..., start_index:end_index],
            height=self.height[..., start_index:end_index],
            valid=self.valid[..., start_index:end_index],
            object_id=self.object_id,
            object_type=self.object_type,

            # these properties can only come from processed file
            state=self.state,
            token_pos=self.token_pos,
            token_heading=self.token_heading,
            token_valid=self.token_valid,
            processed_object_id=self.processed_object_id,
            av_id=self.av_id,
            processed_av_id=self.processed_av_id,
        )

    def gather_objects(self, object_indices: Tensor):
        assert object_indices.ndim == 1, "object_indices must be 1D"
        return ObjectTrajectories(
            x=torch.index_select(self.x, dim=-2, index=object_indices),
            y=torch.index_select(self.y, dim=-2, index=object_indices),
            z=torch.index_select(self.z, dim=-2, index=object_indices),
            heading=torch.index_select(self.heading, dim=-2, index=object_indices),
            length=torch.index_select(self.length, dim=-2, index=object_indices),
            width=torch.index_select(self.width, dim=-2, index=object_indices),
            height=torch.index_select(self.height, dim=-2, index=object_indices),
            valid=torch.index_select(self.valid, dim=-2, index=object_indices),
            object_id=torch.index_select(self.object_id, dim=-1, index=object_indices),
            object_type=torch.index_select(self.object_type, dim=-1, index=object_indices),

            # these properties can only come from processed file
            state=self.state,
            token_pos=self.token_pos,
            token_heading=self.token_heading,
            token_valid=self.token_valid,
            processed_object_id=self.processed_object_id,
            av_id=self.av_id,
            processed_av_id=self.processed_av_id,
        )

    def gather_objects_by_id(self, object_ids: Tensor):
        indices = _arg_gather(self.object_id, object_ids)
        return self.gather_objects(indices)

    @classmethod
    def _get_init_dict_from_processed(cls, scenario: dict):
        """Load from processed pkl data"""
        position = scenario['agent']['position']
        heading = scenario['agent']['heading']
        shape = scenario['agent']['shape']
        object_ids = scenario['agent']['id']
        object_types = scenario['agent']['type']
        valid = scenario['agent']['valid_mask']

        init_dict = dict(x=position[..., 0],
                         y=position[..., 1],
                         z=position[..., 2],
                         heading=heading,
                         length=shape[..., 0],
                         width=shape[..., 1],
                         height=shape[..., 2],
                         valid=valid,
                         object_ids=object_ids,
                         object_types=object_types)

        return init_dict

    @classmethod
    def _get_init_dict_from_raw(cls,
                                scenario: scenario_pb2.Scenario): # type: ignore

        """Load from tfrecords data"""
        states, dimensions, objects = [], [], []
        for track in scenario.tracks:  # n_object
            # Iterate over a single object's states.
            track_states, track_dimensions = [], []
            for state in track.states:  # n_timestep
                track_states.append((state.center_x, state.center_y, state.center_z,
                                     state.heading, state.valid))
                track_dimensions.append((state.length, state.width, state.height))
            # Adds to the global states.
            states.append(list(zip(*track_states)))
            dimensions.append(list(zip(*track_dimensions)))
            objects.append((track.id, track.object_type))

        # Unpack and convert to tf tensors.
        x, y, z, heading, valid = [torch.tensor(s) for s in zip(*states)]
        length, width, height = [torch.tensor(s) for s in zip(*dimensions)]
        object_ids, object_types = [torch.tensor(s) for s in zip(*objects)]

        av_id = object_ids[scenario.sdc_track_index]

        init_dict = dict(x=x, y=y, z=z,
                         heading=heading,
                         length=length,
                         width=width,
                         height=height,
                         valid=valid,
                         object_id=object_ids,
                         object_type=object_types,
                         av_id=int(av_id))

        return init_dict

    @classmethod
    def from_scenario(cls,
                        scenario: scenario_pb2.Scenario, # type: ignore
                        processed_scenario: Optional[dict]=None,
                        from_where: str='raw'):

        if from_where == 'raw':
            init_dict = cls._get_init_dict_from_raw(scenario)
        elif from_where == 'processed':
            assert processed_scenario is not None, '`processed_scenario` should be given!'
            init_dict = cls._get_init_dict_from_processed(processed_scenario)
        else:
            raise RuntimeError(f'Invalid from {from_where}')

        if processed_scenario is not None:
            init_dict.update(state=processed_scenario['agent']['state_idx'],
                             token_pos=processed_scenario['agent']['token_pos'],
                             token_heading=processed_scenario['agent']['token_heading'],
                             token_valid=processed_scenario['agent']['raw_agent_valid_mask'],
                             processed_object_id=processed_scenario['agent']['id'],
                             processed_av_id=int(processed_scenario['agent']['id'][
                                 processed_scenario['agent']['av_idx']
                             ]),
            )

        return cls(**init_dict)


@dataclass
class ScenarioRollouts:
    scenario_id: Optional[str] = None
    joint_scenes: List[ObjectTrajectories] = field(default_factory=list)


""" Conversion Methods """

def scenario_to_trajectories(
    scenario: scenario_pb2.Scenario, # type: ignore
    processed_scenario: Optional[dict]=None,
    from_where: Optional[str]='raw',
    remove_history: Optional[bool]=False
) -> ObjectTrajectories:
    """Converts a WOMD Scenario proto into the `ObjectTrajectories`.

    Returns:
    A `ObjectTrajectories` with trajectories copied from data.
    """
    trajectories = ObjectTrajectories.from_scenario(scenario,
                                                    processed_scenario,
                                                    from_where,
                    )
    # Slice by the required sim agents.
    sim_agent_ids = get_sim_agent_ids(scenario)
    # CONSOLE.log(f'sim_agent_ids of log scenario: {sim_agent_ids} total: {len(sim_agent_ids)}')
    trajectories = trajectories.gather_objects_by_id(torch.tensor(sim_agent_ids))

    if remove_history:
        # Slice in time to only include steps after `current_time_index`.
        trajectories = trajectories.slice_time(submission_specs.CURRENT_TIME_INDEX + 1)  # 10 + 1
        if trajectories.valid.shape[-1] != submission_specs.N_SIMULATION_STEPS:  # 80 simulated steps
            raise ValueError(
                'The Scenario used does not include the right number of time steps. '
                f'Expected: {submission_specs.N_SIMULATION_STEPS}, '
                f'Actual: {trajectories.valid.shape[-1]}.')

    return trajectories


def _unbatch(src: Tensor, batch: Tensor, dim: int = 0) -> List[Tensor]:
    sizes = degree(batch, dtype=torch.long).tolist()
    return src.split(sizes, dim)


def get_scenario_id_int_tensor(scenario_id: List[str], device: torch.device=torch.device('cpu')) -> torch.Tensor:
    scenario_id_int_tensor = []
    for str_id in scenario_id:
        int_id = [-1] * 16  # max_len of scenario_id string is 16
        for i, c in enumerate(str_id):
            int_id[i] = ord(c)
        scenario_id_int_tensor.append(
            torch.tensor(int_id, dtype=torch.int32, device=device)
        )
    return torch.stack(scenario_id_int_tensor, dim=0)  # [n_scenario, 16]


def output_to_rollouts(scenario: dict) -> List[ScenarioRollouts]:  # n_scenario
    # scenario_id: Tensor,    # [n_scenario, n_str_length]
    # agent_id: Tensor,       # [n_agent, n_rollout]
    # agent_batch: Tensor,    # [n_agent]
    # pred_traj: Tensor,      # [n_agent, n_rollout, n_step, 2]
    # pred_z: Tensor,         # [n_agent, n_rollout, n_step]
    # pred_head: Tensor,      # [n_agent, n_rollout, n_step]
    # pred_shape: Tensor,     # [n_agent, n_rollout, 3]
    # pred_type: Tensor,      # [n_agent, n_rollout]
    # pred_state: Tensor,     # [n_agent, n_rollout, n_step]
    scenario_id = scenario['scenario_id']
    n_scenario = scenario_id.shape[0]
    # ! default infgen is an INT we boradcast it to a list of INT
    if 'av_id' in scenario:
        av_id = [int(x) for x in scenario['av_id']]
    else:
        av_id = [-1] * n_scenario
    # av_id = (
    #     scenario['av_id'] if 'av_id' in scenario else -1
    # )
    agent_id = scenario['agent_id']
    agent_batch = scenario['agent_batch']
    pred_traj = scenario['pred_traj']
    pred_z = scenario['pred_z']
    pred_head = scenario['pred_head']
    pred_shape = scenario['pred_shape']
    pred_type = scenario['pred_type']
    pred_state = (
        scenario['pred_state'] if 'pred_state' in scenario else
        torch.zeros_like(pred_z).long()
    )
    pred_valid = scenario['pred_valid']
    token_pos = scenario['token_pos']
    token_head = scenario['token_head']

    # CONSOLE.log("Generate scenario rollouts ...")
    # CONSOLE.log(f'scenario_id: {scenario_id}')
    # CONSOLE.log(f'agent_id: {agent_id.flatten()} total: {agent_id.shape}')
    # CONSOLE.log(f'av_id: {av_id}')
    # CONSOLE.log(f'agent_batch: {agent_batch} total: {agent_batch.shape}')
    # CONSOLE.log(f'pred_traj: {pred_traj.shape}')
    # CONSOLE.log(f'pred_z: {pred_z.shape}')
    # CONSOLE.log(f'pred_head: {pred_head.shape}')
    # CONSOLE.log(f'pred_shape: {pred_shape.shape}')
    # CONSOLE.log(f'pred_type: {pred_type.shape}')
    # CONSOLE.log(f'pred_state: {pred_state.shape}')
    # CONSOLE.log(f'token_pos: {token_pos.shape}')
    # CONSOLE.log(f'token_head: {token_head.shape}')

    scenario_id = scenario_id.cpu().numpy()
    n_agent, n_rollout, n_step, _ = pred_traj.shape
    agent_id = _unbatch(agent_id, agent_batch)
    pred_traj = _unbatch(pred_traj, agent_batch)
    pred_z = _unbatch(pred_z, agent_batch)
    pred_head = _unbatch(pred_head, agent_batch)
    pred_shape = _unbatch(pred_shape, agent_batch)
    pred_type = _unbatch(pred_type, agent_batch)
    pred_state = _unbatch(pred_state, agent_batch)
    pred_valid = _unbatch(pred_valid, agent_batch)
    token_pos = _unbatch(token_pos, agent_batch)
    token_head = _unbatch(token_head, agent_batch)

    agent_id = [x.cpu() for x in agent_id]
    pred_traj = [x.cpu() for x in pred_traj]
    pred_z = [x.cpu() for x in pred_z]
    pred_head = [x.cpu() for x in pred_head]
    pred_shape = [x[:, :, None].repeat(1, 1, n_step, 1).cpu() for x in pred_shape]
    # pred_type = [x[:, :, None].repeat(1, 1, n_step, 1).cpu() for x in pred_type] This is a bug from Infgen, although it does not affect the final result
    pred_type = [x.cpu() for x in pred_type]
    pred_state = [x.cpu() for x in pred_state]
    pred_valid = [x.cpu() for x in pred_valid]
    token_pos = [x.cpu() for x in token_pos]
    token_head = [x.cpu() for x in token_head]
    scenario_rollouts = []
    for i_scenario in range(n_scenario):
        joint_scenes = []
        for i_rollout in range(n_rollout):  # 1
            joint_scenes.append(
                ObjectTrajectories(
                    x=pred_traj[i_scenario][:, i_rollout, :, 0],
                    y=pred_traj[i_scenario][:, i_rollout, :, 1],
                    z=pred_z[i_scenario][:, i_rollout],
                    heading=pred_head[i_scenario][:, i_rollout],
                    length=pred_shape[i_scenario][:, i_rollout, :, 0],
                    width=pred_shape[i_scenario][:, i_rollout, :, 1],
                    height=pred_shape[i_scenario][:, i_rollout, :, 2],
                    valid=pred_valid[i_scenario][:, i_rollout],
                    state=pred_state[i_scenario][:, i_rollout],
                    object_id=agent_id[i_scenario][:, i_rollout],
                    processed_object_id=agent_id[i_scenario][:, i_rollout],
                    object_type=pred_type[i_scenario][:, i_rollout],
                    token_pos=token_pos[i_scenario][:, i_rollout, :, :2],
                    token_heading=token_head[i_scenario][:, i_rollout],
                    token_valid=pred_state[i_scenario][:, i_rollout].bool(),
                    av_id=av_id[i_scenario],
                    processed_av_id=av_id[i_scenario],
                )
            )

        _str_scenario_id = "".join([chr(x) for x in scenario_id[i_scenario] if x > 0])
        scenario_rollouts.append(
            ScenarioRollouts(
                joint_scenes=joint_scenes, scenario_id=_str_scenario_id
            )
        )

    # CONSOLE.log(f'n_scenario: {len(scenario_rollouts)}')
    # CONSOLE.log(f'n_rollout: {len(scenario_rollouts[0].joint_scenes)}')
    # CONSOLE.log(f'x shape: {scenario_rollouts[0].joint_scenes[0].x.shape}')

    return scenario_rollouts


""" Compute Metric Features """

def _compute_metametric(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    metrics: long_metrics_pb2.SimAgentMetrics, # type: ignore
):
    """Computes the meta-metric aggregation."""
    metametric = 0.0
    for field_name in _METRIC_FIELD_NAMES:
        likelihood_field_name = field_name + '_likelihood'
        weight = getattr(config, field_name).metametric_weight
        metric_score = getattr(metrics, likelihood_field_name)
        metametric += weight * metric_score
    return metametric


def _compute_metametric_long(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    metrics: Dict[str, Tensor],
):
    """Computes the meta-metric aggregation."""
    metametric = torch.zeros((metrics['time_to_collision_likelihood'].shape[1]))
    for field_name in _METRIC_FIELD_NAMES:
        likelihood_field_name = field_name + '_likelihood'
        weight = getattr(config, field_name).metametric_weight
        metric_score = metrics[likelihood_field_name][0]
        try:
            metametric += weight * metric_score
        except RuntimeError:
            CONSOLE.log(f'weight: {weight} metametric: {metametric.shape}, metric_score: {metric_score.shape}, field_name: {field_name}')
            raise RuntimeError
    for field_name in _METRIC_FIELD_NAMES:
        likelihood_field_name = field_name + '_likelihood'
        metric_score = metrics[likelihood_field_name][0]
        # metametric[metric_score == 0] = 0.
    return metametric

@dataclasses.dataclass(frozen=True)
class MetricFeatures:

    object_id: Tensor
    valid: Tensor
    linear_speed: Tensor
    linear_acceleration: Tensor
    angular_speed: Tensor
    angular_acceleration: Tensor
    distance_to_nearest_object: Tensor
    collision_per_step: Tensor
    time_to_collision: Tensor
    distance_to_road_edge: Tensor
    offroad_per_step: Tensor
    num_placement: Tensor
    num_removement: Tensor
    distance_placement: Tensor
    distance_removement: Tensor
    average_displacement_error: Tensor
    def slice(self, start: int, end: int):
        return MetricFeatures(
            object_id=self.object_id if self.object_id is not None else None,
            valid=self.valid[:, start:end] if self.valid is not None else None,
            linear_speed=self.linear_speed[:, start:end] if self.linear_speed is not None else None,
            linear_acceleration=self.linear_acceleration[:, start:end] if self.linear_acceleration is not None else None,
            angular_speed=self.angular_speed[:, start:end] if self.angular_speed is not None else None,
            angular_acceleration=self.angular_acceleration[:, start:end] if self.angular_acceleration is not None else None,
            distance_to_nearest_object=self.distance_to_nearest_object[:, start:end] if self.distance_to_nearest_object is not None else None,
            collision_per_step=self.collision_per_step[:, start:end] if self.collision_per_step is not None else None,
            time_to_collision=self.time_to_collision[:, start:end] if self.time_to_collision is not None else None,
            distance_to_road_edge=self.distance_to_road_edge[:, start:end] if self.distance_to_road_edge is not None else None,
            offroad_per_step=self.offroad_per_step[:, start:end] if self.offroad_per_step is not None else None,
            num_placement=self.num_placement[:, start:end] if self.num_placement is not None else None,
            num_removement=self.num_removement[:, start:end] if self.num_removement is not None else None,
            distance_placement=self.distance_placement[:, start:end] if self.distance_placement is not None else None,
            distance_removement=self.distance_removement[:, start:end] if self.distance_removement is not None else None,
            average_displacement_error=self.average_displacement_error[:, start:end] if self.average_displacement_error is not None else None,
        )
    def to_cpu(self):
        return MetricFeatures(
            object_id=self.object_id.cpu() if self.object_id is not None else None,
            valid=self.valid.cpu() if self.valid is not None else None,
            linear_speed=self.linear_speed.cpu() if self.linear_speed is not None else None,
            linear_acceleration=self.linear_acceleration.cpu() if self.linear_acceleration is not None else None,
            angular_speed=self.angular_speed.cpu() if self.angular_speed is not None else None,
            angular_acceleration=self.angular_acceleration.cpu() if self.angular_acceleration is not None else None,
            distance_to_nearest_object=self.distance_to_nearest_object.cpu() if self.distance_to_nearest_object is not None else None,
            collision_per_step=self.collision_per_step.cpu() if self.collision_per_step is not None else None,
            time_to_collision=self.time_to_collision.cpu() if self.time_to_collision is not None else None,
            distance_to_road_edge=self.distance_to_road_edge.cpu() if self.distance_to_road_edge is not None else None,
            offroad_per_step=self.offroad_per_step.cpu() if self.offroad_per_step is not None else None,
            num_placement=self.num_placement.cpu() if self.num_placement is not None else None,
            num_removement=self.num_removement.cpu() if self.num_removement is not None else None,
            distance_placement=self.distance_placement.cpu() if self.distance_placement is not None else None,
            distance_removement=self.distance_removement.cpu() if self.distance_removement is not None else None,
            average_displacement_error=self.average_displacement_error.cpu() if self.average_displacement_error is not None else None,
        )
    def to_cuda(self, device: torch.device=torch.device('cuda')):
        return MetricFeatures(
            object_id=self.object_id.cuda(device) if self.object_id is not None else None,
            valid=self.valid.cuda(device) if self.valid is not None else None,
            linear_speed=self.linear_speed.cuda(device) if self.linear_speed is not None else None,
            linear_acceleration=self.linear_acceleration.cuda(device) if self.linear_acceleration is not None else None,
            angular_speed=self.angular_speed.cuda(device) if self.angular_speed is not None else None,
            angular_acceleration=self.angular_acceleration.cuda(device) if self.angular_acceleration is not None else None,
            distance_to_nearest_object=self.distance_to_nearest_object.cuda(device) if self.distance_to_nearest_object is not None else None,
            collision_per_step=self.collision_per_step.cuda(device) if self.collision_per_step is not None else None,
            time_to_collision=self.time_to_collision.cuda(device) if self.time_to_collision is not None else None,
            distance_to_road_edge=self.distance_to_road_edge.cuda(device) if self.distance_to_road_edge is not None else None,
            offroad_per_step=self.offroad_per_step.cuda(device) if self.offroad_per_step is not None else None,
            num_placement=self.num_placement.cuda(device) if self.num_placement is not None else None,
            num_removement=self.num_removement.cuda(device) if self.num_removement is not None else None,
            distance_placement=self.distance_placement.cuda(device) if self.distance_placement is not None else None,
            distance_removement=self.distance_removement.cuda(device) if self.distance_removement is not None else None,
            average_displacement_error=self.average_displacement_error.cuda(device) if self.average_displacement_error is not None else None,
        )
    @classmethod
    def from_file(cls, file_path: str):

        if not os.path.exists(file_path):
            raise FileNotFoundError(f'Not found file {file_path}')

        with open(file_path, 'rb') as f:
            feat_dict = load_pickle(f)

        fields = [field.name for field in dataclasses.fields(cls)]
        init_dict = dict()
        
        for field_name in fields:
            if field_name in feat_dict:
                init_dict[field_name] = feat_dict[field_name]
            else:
                init_dict[field_name] = None

        return cls(**init_dict)

    def unfold(self, size: int, step: int):
        return MetricFeatures(
            object_id=self.object_id,
            valid=self.valid.unfold(1, size, step),
            linear_speed=self.linear_speed.unfold(1, size, step),
            linear_acceleration=self.linear_acceleration.unfold(1, size, step),
            angular_speed=self.angular_speed.unfold(1, size, step),
            angular_acceleration=self.angular_acceleration.unfold(1, size, step),
            distance_to_nearest_object=self.distance_to_nearest_object.unfold(1, size, step),
            collision_per_step=self.collision_per_step.unfold(1, size, step),
            time_to_collision=self.time_to_collision.unfold(1, size, step),
            distance_to_road_edge=self.distance_to_road_edge.unfold(1, size, step),
            offroad_per_step=self.offroad_per_step.unfold(1, size, step),
            num_placement=self.num_placement.unfold(1, size // SHIFT, step // SHIFT),
            num_removement=self.num_removement.unfold(1, size // SHIFT, step // SHIFT),
            distance_placement=self.distance_placement.unfold(1, size // SHIFT, step // SHIFT),
            distance_removement=self.distance_removement.unfold(1, size // SHIFT, step // SHIFT),
            average_displacement_error=None,
        )


def compute_metric_features(
    simulate_trajectories: ObjectTrajectories,
    evaluate_agent_ids: Optional[Tensor]=None,
    scenario_log: Optional[scenario_pb2.Scenario]=None, # type: ignore
) -> MetricFeatures:
    if evaluate_agent_ids is not None:
        evaluate_trajectories = simulate_trajectories.gather_objects_by_id(
            evaluate_agent_ids
        )
    else:
        evaluate_trajectories = simulate_trajectories
    # valid mask
    validity_mask = evaluate_trajectories.valid
    validity_mask = validity_mask[:, submission_specs.CURRENT_TIME_INDEX + 1:]
    # # ! Kinematics-related features, i.e. speed and acceleration, this needs
    # history steps to be prepended to make the first evaluate step valid.
    # Resulted `lienar_speed` and others: (n_object_to_evaluate, n_future_step)
    linear_speed, linear_accel, angular_speed, angular_accel = (
        trajectory_features.compute_kinematic_features(
            evaluate_trajectories.x,
            evaluate_trajectories.y,
            evaluate_trajectories.z,
            evaluate_trajectories.heading,
            seconds_per_step=submission_specs.STEP_DURATION_SECONDS))
    # Removes the data corresponding to the history time interval.
    linear_speed, linear_accel, angular_speed, angular_accel = (
        map(lambda t: t[:, submission_specs.CURRENT_TIME_INDEX + 1:],
            [linear_speed, linear_accel, angular_speed, angular_accel])
    )
    # ! Distances to nearest objects.
    if evaluate_agent_ids is not None:
        # for intreseted agents only, as defined in stanard short-term metrics
        evaluate_object_mask = torch.isin(simulate_trajectories.object_id, evaluate_agent_ids).bool()
    else:
        # for long-term there are no interested agents, so consider all objects
        evaluate_object_mask = torch.ones(len(simulate_trajectories.object_id)).bool()
    distances_to_objects = interact_features.compute_distance_to_nearest_object(
        center_x=simulate_trajectories.x,
        center_y=simulate_trajectories.y,
        center_z=simulate_trajectories.z,
        length=simulate_trajectories.length,
        width=simulate_trajectories.width,
        height=simulate_trajectories.height,
        heading=simulate_trajectories.heading,
        valid=simulate_trajectories.valid,
        evaluated_object_mask=evaluate_object_mask,
    )
    distances_to_objects = (
        distances_to_objects[:, submission_specs.CURRENT_TIME_INDEX + 1:])
    is_colliding_per_step = torch.lt(
        distances_to_objects, interact_features.COLLISION_DISTANCE_THRESHOLD)
    # ! Time to collision
    times_to_collision = (
        interact_features.compute_time_to_collision_with_object_in_front(
            center_x=simulate_trajectories.x,
            center_y=simulate_trajectories.y,
            length=simulate_trajectories.length,
            width=simulate_trajectories.width,
            heading=simulate_trajectories.heading,
            valid=simulate_trajectories.valid,
            evaluated_object_mask=evaluate_object_mask,
            seconds_per_step=submission_specs.STEP_DURATION_SECONDS,
        )
    )
    times_to_collision = times_to_collision[:, submission_specs.CURRENT_TIME_INDEX + 1:]

    # ! Distance to road edge 
    # ! NOTICE YOU NEED TO PROVIDE THE `scenario_log` TO ENABLE THIS
    if scenario_log is not None:
        road_edges = []
        for map_feature in scenario_log.map_features:
            if map_feature.HasField('road_edge'):
                road_edges.append(map_feature.road_edge.polyline)
        distances_to_road_edge = map_features.compute_distance_to_road_edge(
            center_x=simulate_trajectories.x,
            center_y=simulate_trajectories.y,
            center_z=simulate_trajectories.z,
            length=simulate_trajectories.length,
            width=simulate_trajectories.width,
            height=simulate_trajectories.height,
            heading=simulate_trajectories.heading,
            valid=simulate_trajectories.valid,
            evaluated_object_mask=evaluate_object_mask,
            road_edge_polylines=road_edges,
        )
        distances_to_road_edge = distances_to_road_edge[:, submission_specs.CURRENT_TIME_INDEX + 1:]

        is_offroad_per_step = torch.gt(
            distances_to_road_edge, map_features.OFFROAD_DISTANCE_THRESHOLD
        )
    else:
        distances_to_road_edge = torch.empty_like(distances_to_objects)
        is_offroad_per_step = torch.empty_like(is_colliding_per_step)

    # ! Placement
    if simulate_trajectories.av_id == simulate_trajectories.processed_av_id == -1 \
        or evaluate_agent_ids is not None:
        n_agent, n_step_10hz = linear_speed.shape
        num_placement = torch.zeros((n_step_10hz // SHIFT,))
        num_removement = torch.zeros((n_step_10hz // SHIFT,))
        distance_placement = torch.zeros((n_agent, n_step_10hz // SHIFT))
        distance_removement = torch.zeros((n_agent, n_step_10hz // SHIFT))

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
        num_placement = num_placement[(submission_specs.CURRENT_TIME_INDEX +1) // SHIFT:]
        num_removement = num_removement[(submission_specs.CURRENT_TIME_INDEX + 1) // SHIFT:]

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
        distance_placement = distance_placement[:, (submission_specs.CURRENT_TIME_INDEX + 1) // SHIFT:]
        distance_removement = distance_removement[:, (submission_specs.CURRENT_TIME_INDEX + 1) // SHIFT:]

    return MetricFeatures(
            object_id=simulate_trajectories.object_id,
            valid=validity_mask,
            # # kinematic
            linear_speed=linear_speed,
            linear_acceleration=linear_accel,
            angular_speed=angular_speed,
            angular_acceleration=angular_accel,
            # interact
            distance_to_nearest_object=distances_to_objects,
            collision_per_step=is_colliding_per_step,
            time_to_collision=times_to_collision,
            # map
            distance_to_road_edge=distances_to_road_edge,
            offroad_per_step=is_offroad_per_step,
            # placement
            num_placement=num_placement[None, ...],
            num_removement=num_removement[None, ...],
            distance_placement=distance_placement,
            distance_removement=distance_removement,
            average_displacement_error=torch.tensor([0]),  # placeholder
    )


@dataclass(frozen=True)
class LogDistributions:

    linear_speed: Tensor
    linear_acceleration: Tensor
    angular_speed: Tensor
    angular_acceleration: Tensor
    distance_to_nearest_object: Tensor
    collision_indication: Tensor
    time_to_collision: Tensor
    num_placement: Tensor
    num_removement: Tensor
    distance_placement: Tensor
    distance_removement: Tensor
    distance_to_road_edge: Optional[Tensor] = None
    offroad_indication: Optional[Tensor] = None

    def to_device(self, device: torch.device | str) -> "LogDistributions":
        """Moves categorical probabilities once instead of per metric window."""
        distributions = {}
        for distribution_field in dataclasses.fields(self):
            distribution = getattr(self, distribution_field.name)
            distributions[distribution_field.name] = (
                None
                if distribution is None
                else torch.distributions.Categorical(
                    probs=distribution.probs.to(device)
                )
            )
        return LogDistributions(**distributions)

""" Compute Metrics """

def _assert_and_return_batch_size(
    log_samples: Tensor, 
    sim_samples: Tensor
) -> int:
    """Asserts consistency in the tensor shapes and returns batch size.

    Args:
        log_samples: A tensor of shape (batch_size, log_sample_size).
        sim_samples: A tensor of shape (batch_size, sim_sample_size).

    Returns:
        The `batch_size`.
    """
    assert log_samples.shape[0] == sim_samples.shape[0], "Log and Sim batch sizes must be equal."
    return log_samples.shape[0]


def _reduce_average_with_validity(
    tensor: Tensor, validity: Tensor) -> Tensor:
    """Returns the tensor's average, only selecting valid items.

    Args:
    tensor: A float tensor of any shape.
    validity: A boolean tensor of the same shape as `tensor`.

    Returns:
    A float tensor of shape (1,), containing the average of the valid elements
    of `tensor`.
    """
    if tensor.shape != validity.shape:
        raise ValueError('Shapes of `tensor` and `validity` must be the same.'
                            f'(Actual: {tensor.shape}, {validity.shape}).')
    cond_sum = torch.sum(torch.where(validity.bool(), tensor, torch.zeros_like(tensor)), dim=-1)
    valid_sum = torch.sum(validity, dim=-1)
    if valid_sum.sum() == 0:
        return torch.full(valid_sum.shape[:2], -torch.inf)
    return cond_sum / valid_sum


def _reduce_mean(tensor: Tensor, dim: Optional[int] = None) -> Tensor:
    validity = (tensor > 0.) & (tensor <= 1.)
    if dim is None:
        sum = torch.sum(torch.where(validity.bool(), tensor, torch.zeros_like(tensor)))
        count = validity.sum().clamp(min=1)
        return sum / count
    else:
        sum = torch.sum(torch.where(validity.bool(), tensor, torch.zeros_like(tensor)), dim=0)
        count = validity.sum(dim=0).clamp(min=1)
        return sum / count



from torch.distributions.kl import kl_divergence

def compute_js_divergence_bernoulli(
    sim_distributions: torch.distributions.Categorical,
    log_distributions: torch.distributions.Categorical, 
) -> Tensor:
    """Compute the JS divergence for bernoulli distribution
    """
    m_probs = (sim_distributions.probs + log_distributions.probs) / 2
    
    m_dist = torch.distributions.Categorical(probs=m_probs)

    kl_p_m = kl_divergence(sim_distributions, m_dist)
    kl_q_m = kl_divergence(log_distributions, m_dist)
    
    js_div = 0.5 * (kl_p_m + kl_q_m)
    return js_div
def log_likelihood_estimate_timeseries(
    field: str,
    feature_config: long_metrics_pb2.SimAgentMetricsConfig.FeatureConfig, # type: ignore
    sim_values: Tensor,
    log_distributions: torch.distributions.Categorical,
    estimate_method: str='histogram',
    js_for_bernoulli: bool = False,
    calc_distribution_distance: bool = False,
) -> Tensor:
    """Computes the log-likelihood estimates for a time-series simulated feature.

    Args:
    feature_config: A time-series compatible `FeatureConfig`.
    log_distributions: A float Tensor with shape (batch_sizie, n_bins).
    sim_values: A float Tensor with shape (n_objects / n_scenarios, n_segments, n_steps).

    Returns:
    A tensor of shape (n_objects, n_steps) containing the simulation probability
    estimates of the simulation features under the logged distribution of the same
    feature.
    """
    assert sim_values.ndim == 3, f'Expect sim_values.ndim==3, got {sim_values.ndim}, shape {sim_values.shape} for {field}' 
    # check device inconsistency
    if sim_values.device != log_distributions.probs.device:
        log_distributions = torch.distributions.Categorical(probs=log_distributions.probs.to(device=sim_values.device))

    sim_values_flat = sim_values.reshape(-1, 1)  # [n_objects * n_segments * n_steps]

    # ! calculate distributions for simulate features
    if estimate_method == 'histogram':
        config = feature_config.histogram
        # We generate `num_bins`+1 edges for the histogram buckets.
        edges = torch.linspace(
            config.min_val,
            config.max_val,
            config.num_bins + 1,
            device=sim_values.device,
        ).float()

    elif estimate_method == 'bernoulli':
        config = (
            long_metrics_pb2.SimAgentMetricsConfig.HistogramEstimate(
                min_val=-0.5, max_val=0.5, num_bins=2,
                additive_smoothing_pseudocount=feature_config.bernoulli.additive_smoothing_pseudocount
            )
        )
        sim_values_flat = sim_values_flat.float()  # cast torch.bool to torch.float32
        # !! the hist is [) so if we set into [-0.5, 0, 0.5], then value=0 will be counted into the second bin!! to fix offroad & collision indication is zero
        edges = torch.tensor(
            [-0.5, 0.25, 0.5], device=sim_values.device
        ).float()


    # why not clamp here? but clamp when calculate log_distributions?
    sim_values_flat = torch.clamp(sim_values_flat, config.min_val, config.max_val)
    # Every flattened row contains one sample. Bucketizing it directly is the
    # same operation as taking argmax over a one-sample histogram, without a
    # JAX round trip.
    max_sim_bin = torch.bucketize(
        sim_values_flat.flatten(), edges[1:-1], right=True
    ).clamp_max(config.num_bins - 1)
    sim_counts = torch.nn.functional.one_hot(
        max_sim_bin, num_classes=config.num_bins
    ).float()
    # if 'placement' in field or 'removement' in field:
    #     print(f'max_sim_bin for {field}: {max_sim_bin}')
    batched_max_sim_bin = max_sim_bin.reshape(1, -1)  # `batch_size` = 1, follows the log distributions

    sim_likelihood = log_distributions.log_prob(batched_max_sim_bin.transpose(0, 1)).flatten()

    if calc_distribution_distance:
        #! after rebuttal making kinematic positive
        # Aggregate one-hot sample counts into a global histogram.
        global_counts = sim_counts.sum(dim=0) # shape: [n_bins]
        
        # Smooth counts to avoid log(0).
        global_counts += 1e-6 
        
        # Build the simulated categorical distribution.
        sim_distribution = torch.distributions.Categorical(probs=global_counts)
        
        # Compare the simulated distribution against the ground-truth target.
        # The target can have shape [1, n_bins], so align batch dimensions.
        js_val = torch.distributions.kl.kl_divergence(
            sim_distribution, log_distributions
        ) 
        # Compute Jensen-Shannon divergence.
        
        # Convert divergence to a score in (0, 1], where larger is better.
        js_score = torch.exp(-js_val)
        
        # Retain NLL for diagnostics and JS score for the reported metric.
        # return torch.stack([sim_likelihood.mean().reshape(1), js_score.reshape(1)], dim=-1)
        return js_score
    if js_for_bernoulli and estimate_method == 'bernoulli':
        # Preserve the original JS-divergence path: this small Bernoulli
        # histogram is computed on CPU, while the main likelihood path stays
        # on the active GPU device.
        log_counts = torch.histogram(
            sim_values_flat.reshape(-1).cpu(),
            bins=edges.cpu(),
        ).hist.unsqueeze(dim=0)
        log_counts += config.additive_smoothing_pseudocount
        sim_distributions = torch.distributions.Categorical(probs=log_counts.to(device=log_distributions.probs.device))
        # # (1, ) -> (1, 1) this unsqueeze to fit compute_feature_bundle
        js_val = compute_js_divergence_bernoulli(sim_distributions, log_distributions).unsqueeze(1)
        # js_val = compute_js_divergence_bernoulli(sim_distributions, log_distributions)
        # normalize js into [0, 1] and reshape into the score
        js_norm = 1- (js_val / torch.log(torch.tensor(2.)))
        # # we put the log here cause we want to recover it from the exp when compute likelihood
        # # and the value is mean
        # js_norm_log = torch.log(js_norm)
        return torch.stack([sim_likelihood.mean().reshape(1, 1), js_norm], dim=-1)
    return sim_likelihood.reshape(*sim_values.shape)  # [n_objects, n_segments, n_steps]


def compute_scenario_metrics_for_bundle(
    config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
    log_distributions: LogDistributions,
    scenario_log: Optional[scenario_pb2.Scenario], # type: ignore
    scenario_rollouts: ScenarioRollouts,
) -> Tuple[long_metrics_pb2.SimAgentMetrics, dict]: # type: ignore

    features_fields = [field.name for field in dataclasses.fields(MetricFeatures)]
    features_fields.remove('object_id')

    # ! compute simluation features
    # CONSOLE.log('[on yellow] Compute sim features [/]')
    sim_features = collections.defaultdict(list)

    for simulate_trajectories in tqdm(scenario_rollouts.joint_scenes, leave=False, desc='rollouts ...'):  # n_rollout=1
        rollout_features = compute_metric_features(
            simulate_trajectories,
            evaluate_agent_ids=None,
            scenario_log=scenario_log
        )

        for field_name in features_fields:
            sim_features[field_name].append(getattr(rollout_features, field_name))

    for field_name in features_fields:
        if sim_features[field_name][0] is not None:
            sim_features[field_name] = torch.concat(sim_features[field_name], dim=0)

    sim_features = MetricFeatures(
        **sim_features, object_id=None,
    )
    # after unfold: linear_speed shape [n_agent, n_window, window_size],
    # num_placement shape [n_scenario=1, n_window, window_size]
    if torch.cuda.is_available():
        sim_features = sim_features.to_cuda()
    else:
        sim_features = sim_features.to_cpu()
    flattened_sim_features = copy.deepcopy(sim_features)
    sim_features = sim_features.unfold(size=WINDOWS_SIZE, step=SHIFT)

    ## ! compute metrics

    # ! kinematics-related metrics
    linear_speed_log_likelihood = log_likelihood_estimate_timeseries(
        field='linear_speed',
        feature_config=config.linear_speed,
        sim_values=sim_features.linear_speed,
        log_distributions=log_distributions.linear_speed,
    )
    angular_speed_log_likelihood = log_likelihood_estimate_timeseries(
        field='angular_speed',
        feature_config=config.angular_speed,
        sim_values=sim_features.angular_speed,
        log_distributions=log_distributions.angular_speed,
    )
    speed_validity, acceleration_validity = (
        trajectory_features.compute_kinematic_validity(flattened_sim_features.valid)
    )
    speed_validity = speed_validity.unfold(1, size=WINDOWS_SIZE, step=SHIFT)
    acceleration_validity = acceleration_validity.unfold(1, size=WINDOWS_SIZE, step=SHIFT)
    linear_speed_likelihood = torch.exp(_reduce_average_with_validity(
        linear_speed_log_likelihood, speed_validity))
    angular_speed_likelihood = torch.exp(_reduce_average_with_validity(
        angular_speed_log_likelihood, speed_validity))
    # CONSOLE.log(f'linear_speed_likelihood: {linear_speed_likelihood}')
    # CONSOLE.log(f'angular_speed_likelihood: {angular_speed_likelihood}')

    linear_accel_log_likelihood = log_likelihood_estimate_timeseries(
        field='linear_acceleration',
        feature_config=config.linear_acceleration,
        sim_values=sim_features.linear_acceleration,
        log_distributions=log_distributions.linear_acceleration,
    )
    angular_accel_log_likelihood = log_likelihood_estimate_timeseries(
        field='angular_acceleration',
        feature_config=config.angular_acceleration,
        sim_values=sim_features.angular_acceleration,
        log_distributions=log_distributions.angular_acceleration,
    )
    linear_accel_likelihood = torch.exp(_reduce_average_with_validity(
        linear_accel_log_likelihood, acceleration_validity))
    angular_accel_likelihood = torch.exp(_reduce_average_with_validity(
        angular_accel_log_likelihood, acceleration_validity))

    # ! collision and distance to other objects.

    sim_collision_indication = torch.any(
        torch.where(sim_features.valid.bool(), sim_features.collision_per_step, False),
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

    # ! placement

    num_placement_log_likelihood = log_likelihood_estimate_timeseries(
        field='num_placement',
        feature_config=config.num_placement,
        sim_values=sim_features.num_placement.float(),
        log_distributions=log_distributions.num_placement,
    )
    num_placement_likelihood = torch.exp(torch.mean(num_placement_log_likelihood))
    num_removement_log_likelihood = log_likelihood_estimate_timeseries(
        field='num_removement',
        feature_config=config.num_removement,
        sim_values=sim_features.num_removement.float(),
        log_distributions=log_distributions.num_removement,
    )
    num_removement_likelihood = torch.exp(torch.mean(num_removement_log_likelihood))

    distance_placement_log_likelihood = log_likelihood_estimate_timeseries(
        field='distance_placement',
        feature_config=config.distance_placement,
        sim_values=sim_features.distance_placement,
        log_distributions=log_distributions.distance_placement,
    )
    distance_placement_validity = sim_features.valid.unfold(-1, SHIFT, SHIFT)[..., 0] & (
        (sim_features.distance_placement > config.distance_placement.histogram.min_val) &
        (sim_features.distance_placement < config.distance_placement.histogram.max_val)
    )
    distance_placement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_placement_log_likelihood, distance_placement_validity))
    distance_removement_log_likelihood = log_likelihood_estimate_timeseries(
        field='distance_removement',
        feature_config=config.distance_removement,
        sim_values=sim_features.distance_removement,
        log_distributions=log_distributions.distance_removement,
    )
    distance_removement_validity = sim_features.valid.unfold(-1, SHIFT, SHIFT)[..., 0] & (
        (sim_features.distance_removement > config.distance_removement.histogram.min_val) &
        (sim_features.distance_removement < config.distance_removement.histogram.max_val)
    )
    distance_removement_likelihood = torch.exp(_reduce_average_with_validity(
        distance_removement_log_likelihood, distance_removement_validity))

    # ! map-related metrics
    sim_offroad_indication = torch.any(
        torch.where(sim_features.valid.bool(), sim_features.offroad_per_step, False),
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
    # ==== Meta metric ====
    likelihood_metrics = {
        'linear_speed_likelihood': float(_reduce_mean(linear_speed_likelihood).cpu().numpy()),
        'linear_acceleration_likelihood': float(_reduce_mean(linear_accel_likelihood).cpu().numpy()),
        'angular_speed_likelihood': float(_reduce_mean(angular_speed_likelihood).cpu().numpy()),
        'angular_acceleration_likelihood': float(_reduce_mean(angular_accel_likelihood).cpu().numpy()),
        'distance_to_nearest_object_likelihood': float(_reduce_mean(distance_to_objects_likelihod).cpu().numpy()),
        'collision_indication_likelihood': float(_reduce_mean(collision_likelihood).cpu().numpy()),
        'time_to_collision_likelihood': float(_reduce_mean(ttc_likelihood).cpu().numpy()),
        'num_placement_likelihood': float(_reduce_mean(num_placement_likelihood).cpu().numpy()),
        'num_removement_likelihood': float(_reduce_mean(num_removement_likelihood).cpu().numpy()),
        'distance_placement_likelihood': float(_reduce_mean(distance_placement_likelihood).cpu().numpy()),
        'distance_removement_likelihood': float(_reduce_mean(distance_removement_likelihood).cpu().numpy()),
        # newly added map
        'offroad_indication_likelihood': float(_reduce_mean(offroad_likelihood).cpu().numpy()),
        'distance_to_road_edge_likelihood': float(_reduce_mean(distance_to_road_edge_likelihood).cpu().numpy()),
    }

    likelihood_metrics_long = {
        'linear_speed_likelihood': _reduce_mean(linear_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'linear_acceleration_likelihood': _reduce_mean(linear_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'angular_speed_likelihood': _reduce_mean(angular_speed_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'angular_acceleration_likelihood': _reduce_mean(angular_accel_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'distance_to_nearest_object_likelihood': _reduce_mean(distance_to_objects_likelihod.cpu(), dim=0).unsqueeze(dim=0),
        'collision_indication_likelihood': _reduce_mean(torch.exp(torch.mean(collision_score.cpu(), dim=-1)), dim=0).unsqueeze(dim=0),
        'time_to_collision_likelihood': _reduce_mean(ttc_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'num_placement_likelihood': torch.exp(torch.mean(num_placement_log_likelihood.cpu(), dim=-1)),
        'num_removement_likelihood': torch.exp(torch.mean(num_removement_log_likelihood.cpu(), dim=-1)),
        'distance_placement_likelihood': _reduce_mean(distance_placement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        'distance_removement_likelihood': _reduce_mean(distance_removement_likelihood.cpu(), dim=0).unsqueeze(dim=0),
        # newly added map
        'offroad_indication_likelihood': _reduce_mean(torch.exp(torch.mean(offroad_score.cpu(), dim=-1)), dim=0).unsqueeze(dim=0),
        'distance_to_road_edge_likelihood': _reduce_mean(distance_to_road_edge_likelihood.cpu(), dim=0).unsqueeze(dim=0),
    }

    metametric = _compute_metametric(
        config, long_metrics_pb2.SimAgentMetrics(**likelihood_metrics)
    )
    metametric_long = _compute_metametric_long(
        config, likelihood_metrics_long
    )
    # CONSOLE.log(f'metametric: {metametric}')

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


""" Log Features """

def _get_log_distributions(
    field: str,
    feature_config: long_metrics_pb2.SimAgentMetricsConfig.FeatureConfig, # type: ignore
    log_values: Tensor,
    estimate_method: str = 'histogram',
) -> Tensor:
    """Computes the log-likelihood estimates for a time-series simulated feature.

    Args:
    feature_config: A time-series compatible `FeatureConfig`.
    log_values: A float Tensor with shape (n_objects, n_steps).
    sim_values: A float Tensor with shape (n_rollouts, n_objects, n_steps).

    Returns:
    A tensor of shape (n_objects, n_steps) containing the log probability
    estimates of the log features under the simulated distribution of the same
    feature.
    """
    assert log_values.ndim == 2, f'Expect log_values.ndim==2, got {log_values.ndim}, shape {log_values.shape} for {field}' 

    # ! estimate
    if estimate_method == 'histogram':
        config = feature_config.histogram
        # We generate `num_bins`+1 edges for the histogram buckets.
        edges = torch.linspace(
            config.min_val, config.max_val, config.num_bins + 1
        ).float()
    elif estimate_method == 'bernoulli':
        config = (
            long_metrics_pb2.SimAgentMetricsConfig.HistogramEstimate(
                min_val=-0.5, max_val=0.5, num_bins=2,
                additive_smoothing_pseudocount=feature_config.bernoulli.additive_smoothing_pseudocount
            )
        )
        log_values = log_values.float()  # cast torch.bool to torch.float32
        # !! the hist is [) so if we set into [-0.5, 0, 0.5], then value=0 will be counted into the second bin!! to fix offroad & collision indication is zero
        edges = torch.tensor([-0.5, 0.25, 1.5]).float()
        # edges = torch.tensor([0, 0.75, 1]).float()


    if 'distance_' in field:
        log_values = log_values[(log_values > config.min_val) & (log_values < config.max_val)]

    if field == 'num_placement':
        log_values = log_values[:, :-2]  # ignore the last two steps
    # [n_objects, n_steps] -> [n_objects * n_steps]
    log_samples = log_values.reshape(-1)


    # Clip the samples to avoid errors with histograms. Nonetheless, the min/max
    # values should be configured to never hit this condition in practice.
    log_samples = torch.clamp(log_samples, config.min_val, config.max_val)

    # Create the categorical distribution for simulation. `tfp.histogram` returns
    # a tensor of shape (num_bins, batch_size), so we need to transpose to conform
    # to `tfp.distribution.Categorical`, which requires `probs` to be
    # (batch_size, num_bins).
    log_counts = torch.histogram(log_samples, bins=edges).hist.unsqueeze(dim=0)  # [1, n_samples]
    log_counts += config.additive_smoothing_pseudocount
    distributions = torch.distributions.Categorical(probs=log_counts.to('cuda' if torch.cuda.is_available() else 'cpu'))
    return distributions


""" Preprocess Methods """

def _dump_log_metric_features(
        pkl_dir: str,
        tfrecords_dir: str,
        save_dir: str,
        transform: WaymoTargetBuilder,
        token_processor: TokenProcessor,
        scenario_id: str,
    ):
    try:

        tqdm.write(f'Processing scenario {scenario_id}')
        save_path = os.path.join(save_dir, f'{scenario_id}.pkl')
        if os.path.exists(save_path):
            print(f'Scenario {scenario_id} already processed, skip.')
            return

        # load gt data
        pkl_file = os.path.join(pkl_dir, f'{scenario_id}.pkl')
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(f"Not found file {pkl_file}")
        tfrecord_file = os.path.join(tfrecords_dir, f'{scenario_id}.tfrecords')
        if not os.path.exists(tfrecord_file):
            raise FileNotFoundError(f"Not found file {tfrecord_file}")

        import tensorflow as tf

        scenario_log = scenario_pb2.Scenario()
        for data in tf.data.TFRecordDataset([tfrecord_file], compression_type=''):
            scenario_log.ParseFromString(bytes(data.numpy()))
            break

        with open(pkl_file, 'rb') as f:
            log_data = pickle.load(f)

        # preprocess data
        log_data = transform._score_trained_agents(log_data)  # get `train_mask`
        log_data = token_processor._tokenize_agent(log_data)

        # convert to `JointScene` and compute features
        log_trajectories = scenario_to_trajectories(scenario_log, processed_scenario=log_data)

        evaluate_agent_ids = None
        # evaluate_agent_ids = torch.Tensor(submission_specs.get_evaluation_sim_agent_ids(scenario_log))
        log_features = compute_metric_features(
            log_trajectories, evaluate_agent_ids=evaluate_agent_ids, scenario_log=scenario_log,
        )

        # save to pkl file
        with open(save_path, 'wb') as f:
            pickle.dump(log_features, f)
            print(f'Saved log metric features for scenario {scenario_id} to {save_path}')

    except Exception as e:
        CONSOLE.log(f'[on red] Failed to process scenario {scenario_id} due to {e}.[/]')
        print(f'Error processing scenario {scenario_id}: {e}')
        return


def dump_log_metric_features(log_dir, save_dir):

    buffer_size = 128

    # file loaders
    pkl_dir = os.path.join(log_dir, 'validation')
    if not os.path.exists(pkl_dir):
        raise RuntimeError(f'Not found folder {pkl_dir}')
    tfrecords_dir = os.path.join(log_dir, 'validation_tfrecords_splitted')
    if not os.path.exists(tfrecords_dir):
        raise RuntimeError(f'Not found folder {tfrecords_dir}')

    files = list(fnmatch.filter(os.listdir(pkl_dir), '*.pkl'))
    json_path = os.path.join(log_dir, 'meta_infos.json')
    meta_infos = json.load(open(json_path, 'r', encoding='utf-8'))['validation']
    CONSOLE.log(f"Loaded meta infos from {json_path}")
    available_scenarios = list(meta_infos.keys())
    df = pd.DataFrame.from_dict(meta_infos, orient='index')
    available_scenarios_set = set(available_scenarios)
    df_filtered = df[(df.index.isin(available_scenarios_set)) & (df['num_agents'] >= 8) & (df['num_agents'] < buffer_size)]
    valid_scenarios = set(df_filtered.index)
    files = list(tqdm(filter(lambda fn: fn.removesuffix('.pkl') in valid_scenarios, files), leave=False))

    scenario_ids = list(map(lambda fn: fn.removesuffix('.pkl'), files))
    CONSOLE.log(f'Loaded {len(scenario_ids)} scenarios from validation split.')

    # initialize
    transform = WaymoTargetBuilder(num_historical_steps=11,
                                   num_future_steps=80,
                                   max_num=32)

    token_processor = TokenProcessor(token_size=2048,
                                     state_token={'invalid': 0, 'valid': 1, 'enter': 2, 'exit': 3},
                                     pl2seed_radius=75)

    partial_dump_gt_metric_features = partial(
        _dump_log_metric_features, pkl_dir, tfrecords_dir, save_dir, transform, token_processor)

    for scenario_id in tqdm(scenario_ids, leave=False, desc='scenarios ...'):

        partial_dump_gt_metric_features(scenario_id)


def batch_dump_log_metric_features(log_dir, save_dir, num_workers=64):

    buffer_size = 128

    # file loaders
    pkl_dir = os.path.join(log_dir, 'validation')
    if not os.path.exists(pkl_dir):
        raise RuntimeError(f'Not found folder {pkl_dir}')
    tfrecords_dir = os.path.join(log_dir, 'validation_tfrecords_splitted')
    if not os.path.exists(tfrecords_dir):
        raise RuntimeError(f'Not found folder {tfrecords_dir}')

    files = list(fnmatch.filter(os.listdir(pkl_dir), '*.pkl'))
    json_path = os.path.join(log_dir, 'meta_infos.json')
    meta_infos = json.load(open(json_path, 'r', encoding='utf-8'))['validation']
    CONSOLE.log(f"Loaded meta infos from {json_path}")
    available_scenarios = list(meta_infos.keys())
    df = pd.DataFrame.from_dict(meta_infos, orient='index')
    available_scenarios_set = set(available_scenarios)
    df_filtered = df[(df.index.isin(available_scenarios_set)) & (df['num_agents'] >= 8) & (df['num_agents'] < buffer_size)]
    valid_scenarios = set(df_filtered.index)
    files = list(tqdm(filter(lambda fn: fn.removesuffix('.pkl') in valid_scenarios, files), leave=False))

    scenario_ids = list(map(lambda fn: fn.removesuffix('.pkl'), files))
    CONSOLE.log(f'Loaded {len(scenario_ids)} scenarios from validation split.')

    # initialize
    transform = WaymoTargetBuilder(num_historical_steps=11,
                                   num_future_steps=80,
                                   max_num=32)

    token_processor = TokenProcessor(token_size=2048,
                                     state_token={'invalid': 0, 'valid': 1, 'enter': 2, 'exit': 3},
                                     pl2seed_radius=75)

    partial_dump_gt_metric_features = partial(
        _dump_log_metric_features, pkl_dir, tfrecords_dir, save_dir, transform, token_processor)

    with multiprocessing.Pool(num_workers) as p:
        list(tqdm(p.imap_unordered(partial_dump_gt_metric_features, scenario_ids), total=len(scenario_ids)))


def aggregate_log_metric_features(load_dir):

    files = list(fnmatch.filter(os.listdir(load_dir), '*.pkl'))
    if 'total_features.pkl' in files:
        files.remove('total_features.pkl')
    CONSOLE.log(f'Loaded {len(files)} scenarios from dumpped log metric features')

    features_fields = [field.name for field in dataclasses.fields(MetricFeatures)]
    features_fields.remove('object_id')
    features_fields.remove('average_displacement_error')

    # load and append
    total_features = collections.defaultdict(list)
    for file in tqdm(files, leave=False, desc='scenario ...'):

        with open(os.path.join(load_dir, file), 'rb') as f:
            log_features = load_pickle(f)

        for field_name in features_fields:
            total_features[field_name].append(getattr(log_features, field_name))

    # aggregate
    features_info = dict()
    for field_name in (pbar := tqdm(features_fields, leave=False)):
        pbar.set_postfix(f=field_name)
        if total_features[field_name][0] is not None:
            total_features[field_name] = torch.concat(total_features[field_name], dim=0)
            features_info[field_name] = total_features[field_name].shape
    CONSOLE.log(f'Aggregated log features:\n{features_info}')

    # save
    save_path = os.path.join(load_dir, 'total_features.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(total_features, f)
    total_features['average_displacement_error'] = None # not used
    CONSOLE.log(f'Saved total features to [green]{save_path}.[/]')

    return MetricFeatures(**total_features, object_id=None)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--dump_log', action='store_true')
    parser.add_argument('--aggregate_log', action='store_true')
    parser.add_argument('--num_workers', type=int, default=32)
    parser.add_argument('--log_dir', type=str, default='data/waymo_processed/')
    parser.add_argument('--save_dir', type=str, default=None, required=False)
    parser.add_argument('--no_batch', action='store_true')
    args = parser.parse_args()

    if args.dump_log:

        save_dir = args.save_dir or os.path.join(args.log_dir, 'log_features')
        os.makedirs(save_dir, exist_ok=True)

        if args.no_batch:
            dump_log_metric_features(args.log_dir, save_dir)
        else:
            batch_dump_log_metric_features(args.log_dir, save_dir)

    elif args.aggregate_log:
        load_dir = args.save_dir or os.path.join(args.log_dir, 'log_features')
        aggregate_log_metric_features(load_dir)
    else:
        parser.error('choose --dump_log or --aggregate_log')
