# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

from typing import List

import torch
from torch import Tensor
from torch_geometric.utils import degree
from waymo_open_dataset.protos import sim_agents_submission_pb2
from src.rosettasim.data.constants import AGENT_SHAPE, AGENT_STATE, SHIFT

def _unbatch(src: Tensor, batch: Tensor, dim: int = 0) -> List[Tensor]:
    sizes = degree(batch, dtype=torch.long).tolist()
    return src.split(sizes, dim)


def get_scenario_rollouts(
    scenario_id: Tensor,  # [n_scenario, n_str_length]
    agent_id: Tensor,  # [n_agent]
    agent_batch: Tensor,  # [n_agent]
    pred_traj: Tensor,  # [n_agent, n_rollout, n_step, 2]
    pred_z: Tensor,  # [n_agent, n_rollout, n_step]
    pred_head: Tensor,  # [n_agent, n_rollout, n_step]
) -> List[sim_agents_submission_pb2.ScenarioRollouts]:
    scenario_id = scenario_id.cpu().numpy()
    agent_id = _unbatch(agent_id, agent_batch)
    pred_traj = _unbatch(pred_traj, agent_batch)
    pred_z = _unbatch(pred_z, agent_batch)
    pred_head = _unbatch(pred_head, agent_batch)
    agent_id = [x.cpu().numpy() for x in agent_id]
    pred_traj = [x.cpu().numpy() for x in pred_traj]
    pred_z = [x.cpu().numpy() for x in pred_z]
    pred_head = [x.cpu().numpy() for x in pred_head]

    n_scenario = scenario_id.shape[0]
    n_rollout = pred_traj[0].shape[1]
    scenario_rollouts = []
    for i_scenario in range(n_scenario):
        joint_scenes = []
        for i_rollout in range(n_rollout):
            simulated_trajectories = []
            for i_agent in range(len(agent_id[i_scenario])):
                simulated_trajectories.append(
                    sim_agents_submission_pb2.SimulatedTrajectory(
                        center_x=pred_traj[i_scenario][i_agent, i_rollout, :, 0],
                        center_y=pred_traj[i_scenario][i_agent, i_rollout, :, 1],
                        center_z=pred_z[i_scenario][i_agent, i_rollout],
                        heading=pred_head[i_scenario][i_agent, i_rollout],
                        object_id=agent_id[i_scenario][i_agent],
                    )
                )
            joint_scenes.append(
                sim_agents_submission_pb2.JointScene(
                    simulated_trajectories=simulated_trajectories
                )
            )

        _str_scenario_id = "".join([chr(x) for x in scenario_id[i_scenario] if x > 0])
        scenario_rollouts.append(
            sim_agents_submission_pb2.ScenarioRollouts(
                joint_scenes=joint_scenes, scenario_id=_str_scenario_id
            )
        )

    return scenario_rollouts


def get_scenario_id_int_tensor(scenario_id: List[str], device: torch.device) -> Tensor:
    scenario_id_int_tensor = []
    for str_id in scenario_id:
        int_id = [-1] * 16  # max_len of scenario_id string is 16
        for i, c in enumerate(str_id):
            int_id[i] = ord(c)
        scenario_id_int_tensor.append(
            torch.tensor(int_id, dtype=torch.int32, device=device)
        )
    return torch.stack(scenario_id_int_tensor, dim=0)  # [n_scenario, 16]


# for long term 
from waymo_open_dataset.utils.sim_agents import submission_specs


def get_smart_agent_state_validate(ego_mask: torch.Tensor, smart_pred_traj:torch.Tensor, agent_batch: Tensor, pl2seed_radius=75):
    '''
    Args:
        ego_mask: [n_agent], bool
        smart_pred_traj: [n_agent, n_rollout, n_step, 2] # in infGen eval, the rollout dim is 1
        agent_batch: [n_agent], int
    Retuens:
        smart_agent_state: [n_agent, n_rollout, n_step//SHIFT], long The state is in token style
        smart_agent_valid: [n_agent, n_rollout, n_step], bool
    '''
    enter_idx = int(AGENT_STATE.index('enter'))
    exit_idx = int(AGENT_STATE.index('exit'))
    invalid_idx = int(AGENT_STATE.index('invalid'))
    valid_idx = int(AGENT_STATE.index('valid'))


    smart_agent_state = torch.ones(smart_pred_traj.shape[:3], dtype=torch.long, device=smart_pred_traj.device)*invalid_idx  # [n_agent,n_rollout ,n_step]
    smart_agent_state[ego_mask]=valid_idx  # the av is always valid

    ego_pred_traj_boardcasted = smart_pred_traj[ego_mask][agent_batch]
    
    others2ego_distance = torch.norm(smart_pred_traj - ego_pred_traj_boardcasted, p=2, dim=-1)  # [n_agent,n_rollout ,n_step]
    '''
        At step t, the agents that first run within the range R, whose Dt ≤ R given D0 : t−1 > R, are considered as entered agents, while those agents with Dt > R and D0 : t−1 ≤ R, are considered as exited agents.
    '''
    # get those within pl2seed_radius
    is_fov_valid = others2ego_distance <= pl2seed_radius  # [n_agent, n_rollout, n_step]
    # put those in the radius as valid
    smart_agent_state = torch.logical_or(is_fov_valid, smart_agent_state).long()
    
    # truncate the timestep now
    # start_time_step = (submission_specs.CURRENT_TIME_INDEX+1)//SHIFT   # (10+1)//2
    start_time_step = 1
    res = smart_agent_state.shape[-1] % SHIFT
    token_state =  smart_agent_state[..., :-res][..., ::SHIFT]  # [n_agent, n_rollout, (n_step-res)//SHIFT], bool
    is_fov_valid_ = is_fov_valid[..., :-res][..., ::SHIFT]
    n_step = token_state.shape[-1]
    for i in range(start_time_step, n_step):
        is_enter = (is_fov_valid_[...,i] == True) & ((is_fov_valid_[...,start_time_step-1:i]).sum(dim=-1) == 0) # [n_agent, n_rollout]
        # we calculate the cumprod along time dim to ensure every element is 1, which means the agents are all within the fov
        is_exit = (is_fov_valid_[...,i] == False) & (torch.cumprod(is_fov_valid_[...,start_time_step-1:i],dim=-1)[...,-1]==1) # [n_agent, n_rollout]
        token_state[...,i][is_enter] = enter_idx
        token_state[...,i][is_exit] = exit_idx
    # this is aligned with the InfGen eval code
    # smart_agent_valid = (smart_agent_state != invalid_idx) & (smart_agent_state != enter_idx)
    return token_state, smart_agent_state  # [n_agent, n_rollout, n_step], long


def get_scenario_long_term_rollouts(
        data,
        smart_pred_traj: Tensor,
        smart_pred_z: Tensor,
        smart_pred_head: Tensor,
        smart_pred_state: dict = None,
        smart_valid: Tensor = None,
        smart_ag_type: Tensor = None,
        smart_ag_shape: Tensor = None,
        token_pos: Tensor = None,
        token_head: Tensor = None,
):
    '''
    convert the smart pred to rollout dict used in infgen eval, if the smart_pred_state and smart_valid are given, we will use them directly, otherwise we will compute them using heuristic function
    args:
        data: the batch data from dataloader
        smart_pred_traj: [n_agent, n_rollout, n_step, 2]
        smart_pred_z: [n_agent, n_rollout, n_step]
        smart_pred_head: [n_agent, n_rollout, n_step]
        smart_pred_state: [n_agent, n_rollout, n_step//SHIFT], long The state is in token style
        smart_valid: [n_agent, n_rollout, n_step], bool
    returns:
        rollouts: dict, the rollout dict used in infgen eval
    '''
    assert (smart_pred_state is None and smart_valid is None) or (smart_pred_state is not None and smart_valid is not None), "Either both smart_pred_state and smart_valid are None, or both are not None"
    # mask = data["agent"]["train_mask"][0]
    agent_shape_from_data = data['agent']['shape'] if smart_ag_shape is None else smart_ag_shape  # [n_agent, 3]
    agent_type_from_data = data['agent']['type'] if smart_ag_type is None else smart_ag_type  # [n_agent]
    agent_role_from_data = data['agent']['role'] 
    scenario_id_from_data = data['scenario_id']
    agent_id_from_data = data['agent']['id']
    agent_batch_from_data = data['agent']['batch']
    tfpath_from_data = data['tfrecord_path']
    agent_position_from_data = data['agent']['position']
    agent_heading_from_data = data['agent']['heading']
    device = smart_pred_traj.device

    veh_mask = agent_type_from_data == 0
    cyc_mask = agent_type_from_data == 2
    ped_mask = agent_type_from_data == 1

    # wrap shape by the defination from infgen here
    agent_shape_from_data[veh_mask] = torch.tensor(AGENT_SHAPE['vehicle'], device=device)
    agent_shape_from_data[cyc_mask] = torch.tensor(AGENT_SHAPE['cyclist'], device=device)
    agent_shape_from_data[ped_mask] = torch.tensor(AGENT_SHAPE['pedstrain'], device=device)

    #! long*
    num_rollout = smart_pred_traj.shape[1]

        
    # to formulate the rollout dict we need to add first 11 steps (1.1s) historical data
    #! TODO this 1: should be change when cal metric!!!!!
    hist_slice_index = submission_specs.CURRENT_TIME_INDEX+1

    hist_traj_concat = agent_position_from_data[:,0:hist_slice_index, :2].unsqueeze(1).repeat(1, num_rollout, 1, 1)  # [n_agent, 1, 11, 2] -> [n_agent, n_rollout, 11, 2]

    hist_z_concat = agent_position_from_data[:,0:hist_slice_index, 2].unsqueeze(1).repeat(1, num_rollout, 1)  # [n_agent, 1, 11] -> [n_agent, n_rollout, 11]
    hist_head_concat = agent_heading_from_data[:, 0:hist_slice_index].unsqueeze(1).repeat(1, num_rollout, 1)  # [n_agent, 1, 11] -> [n_agent, n_rollout, 11]
    
    smart_valid_hist = data['agent']['valid_mask'][:, 0:hist_slice_index].unsqueeze(1).repeat(1, num_rollout, 1)
    state_2hz = data['tokenized_agent']['state_idx']
    state_2hz = state_2hz[:, :hist_slice_index//5].unsqueeze(1).repeat(1, num_rollout, 1)
    # padding those inserted one
    m = smart_pred_traj.shape[0]
    n = agent_position_from_data.shape[0]
    ego_mask = agent_role_from_data[...,0] # [n_agent], bool
    if m != n:
        pad_num = m-n
        pad_hist_traj = torch.zeros((pad_num, *hist_traj_concat.shape[1:]), device=device)
        pad_hist_z = torch.zeros((pad_num, *hist_z_concat.shape[1:]), device=device)
        pad_hist_head = torch.zeros((pad_num, *hist_head_concat.shape[1:]), device=device)
        hist_traj_concat = torch.cat([hist_traj_concat, pad_hist_traj], dim=0)
        hist_z_concat = torch.cat([hist_z_concat, pad_hist_z], dim=0)
        hist_head_concat = torch.cat([hist_head_concat, pad_hist_head], dim=0)
        hist_state_2hz_concat = torch.zeros((pad_num, *state_2hz.shape[1:]), dtype=torch.long, device=device)
        hist_valid_concat = torch.zeros((pad_num, *smart_valid_hist.shape[1:]), dtype=torch.bool, device=device)

        state_2hz = torch.cat([state_2hz, hist_state_2hz_concat], dim=0)
        smart_valid_hist = torch.cat([smart_valid_hist, hist_valid_concat], dim=0)
        #! BUGFIX Jan/31, agent_id_from_data&agent_batch_from_data shape  may not be aligned with smart_pred_traj shape, need to check and fix
        agent_batch_from_data = torch.cat([agent_batch_from_data, agent_batch_from_data.new_zeros(pad_num)], dim=0)
        max_ag_id_now = agent_id_from_data.max().item()
        agent_id_from_data_pad = torch.arange(max_ag_id_now+1, max_ag_id_now+pad_num+1, device=device, dtype=agent_id_from_data.dtype)
        agent_id_from_data = torch.cat([agent_id_from_data, agent_id_from_data_pad], dim=0)
        pad_ego_mask = torch.zeros((pad_num,), dtype=torch.bool, device=device)
        ego_mask = torch.cat([ego_mask, pad_ego_mask], dim=0)
        
    smart_pred_traj = torch.cat([hist_traj_concat, smart_pred_traj], dim=2)  # [n_agent, n_rollout, n_step+11, 2]
    smart_pred_z = torch.cat([hist_z_concat, smart_pred_z], dim=2)  # [n_agent, n_rollout, n_step+11]
    smart_pred_head = torch.cat([hist_head_concat, smart_pred_head], dim=2)  # [n_agent, n_rollout, n_step+11]

    
    if (smart_pred_state is None) and (smart_valid is None):
        smart_pred_state, smart_valid = get_smart_agent_state_validate(ego_mask, smart_pred_traj, agent_batch_from_data)  # [n_agent, n_rollout, n_step], [n_agent, n_rollout, n_step], bool
    else: # non-smart
        pred_state_2hz = smart_pred_state['pred_state_2hz']
        smart_pred_state = torch.concat([state_2hz, pred_state_2hz], dim=2)  # [n_agent, n_rollout, n_step//5+2]
        smart_valid = torch.cat([smart_valid_hist, smart_valid], dim=2).bool()  # [n_agent, n_rollout, n_step+11], bool
        # # also you need to put out of 75 into invalid, we dont do this during rollout is to keep training&inference consistent
        # ego_pos = smart_pred_traj[ego_mask][:,0,:]  # [n_step+11, 2]
        # others2ego_distance = torch.norm(smart_pred_traj - ego_pos.unsqueeze(0), p=2, dim=-1)  # [n_agent,n_rollout ,n_step+11]
        # is_fov_valid = others2ego_distance <= 75  # [n_agent, n_rollout, n_step+11]
        # import pdb; pdb.set_trace()
        # smart_valid = smart_valid & is_fov_valid
        
    # debug get the number of each state
    # for i, state in enumerate(AGENT_STATE):
    #     num_state = (smart_pred_state == i).sum().item()
    #     print(f'state: {state}, num: {num_state}')

    # ! make sure the length after slicing is divisible by SHIFT, will drop the last few steps if not
    res = smart_valid.shape[-1] % SHIFT

    # This is the canonical on-disk schema consumed by the RTE evaluator.
    rollouts = dict(
        _scenario_id=scenario_id_from_data,
        scenario_id=get_scenario_id_int_tensor(scenario_id_from_data, device),
        agent_id=agent_id_from_data.unsqueeze(-1).repeat(1,num_rollout),                         # [n_agent, n_rollout]
        agent_batch=agent_batch_from_data,                                                                  # [n_agent]
        pred_traj=smart_pred_traj,                                                                # [n_agent, n_rollout, n_step+11, 2] 
        pred_z=smart_pred_z,                                                                      # [n_agent, n_rollout, n_step+11]
        pred_head=smart_pred_head,                                                                # [n_agent, n_rollout, n_step+11]
        pred_shape=agent_shape_from_data.unsqueeze(1).repeat(1,num_rollout,1),             # [n_agent, n_rollout, 3]
        pred_type=agent_type_from_data.unsqueeze(-1).repeat(1,num_rollout),                # [n_agent, n_rollout]
        pred_state=smart_pred_state,                                             # [n_agent, n_rollout, (n_step+11) // shift]
        pred_valid=smart_valid.bool(),                                                                   # [n_agent, n_rollout, n_step+11]
        token_pos = smart_pred_traj[...,:-res, :][...,::SHIFT,:] if token_pos is None else token_pos,                                 # (num_agent, num_rollout, (n_step+11) // shift, 2) here 
        token_head = smart_pred_head[...,:-res][...,::SHIFT] if token_head is None else token_head,                                # (num_agent, num_rollout, (n_step+11) // shift) here
        tfrecord_path=tfpath_from_data,                                                             # is a list of paths
        av_id = agent_id_from_data[ego_mask].cpu().tolist(),                                                        # should be a lits of int
    )
    return rollouts


def get_first_rollout_for_visualization(
    rollouts: dict,
    history_state_2hz: Tensor = None,
    future_state_10hz: Tensor = None,
) -> dict:
    """Create a visualization view without changing the eval rollouts.

    RTE keeps the canonical 2Hz state. The legacy visualization uses the
    10Hz state, so an optional 10Hz view is reconstructed only for plotting.
    """
    pred_traj = rollouts["pred_traj"]
    assert pred_traj.ndim == 4, (
        "Eval rollouts must keep pred_traj shaped as "
        f"[agent, rollout, time, 2], got {tuple(pred_traj.shape)}"
    )
    num_rollouts = pred_traj.shape[1]
    assert num_rollouts > 0, "Cannot visualize an empty rollout set."

    av_id = rollouts.get("av_id")
    assert isinstance(av_id, list), "Eval rollouts must store av_id as a list."
    assert len(av_id) == rollouts["scenario_id"].shape[0], (
        "Expected one AV id per scenario, "
        f"got {len(av_id)} ids for {rollouts['scenario_id'].shape[0]} scenarios."
    )

    visualization_rollouts = dict(rollouts)
    for key in (
        "agent_id",
        "pred_traj",
        "pred_z",
        "pred_head",
        "pred_shape",
        "pred_type",
        "pred_state",
        "pred_valid",
        "token_pos",
        "token_head",
    ):
        value = visualization_rollouts[key]
        assert value.ndim >= 2 and value.shape[1] == num_rollouts, (
            f"{key} must have rollout dimension {num_rollouts}, "
            f"got {tuple(value.shape)}"
        )
        visualization_rollouts[key] = value[:, 0]

    if future_state_10hz is not None:
        assert history_state_2hz is not None, (
            "history_state_2hz is required when future_state_10hz is provided."
        )
        history_steps = submission_specs.CURRENT_TIME_INDEX + 1
        num_agents = pred_traj.shape[0]
        if history_state_2hz.shape[0] < num_agents:
            pad = history_state_2hz.new_zeros(
                (num_agents - history_state_2hz.shape[0], history_state_2hz.shape[1])
            )
            history_state_2hz = torch.cat((history_state_2hz, pad), dim=0)
        assert history_state_2hz.shape[0] == num_agents
        history_state_10hz = history_state_2hz.repeat_interleave(
            SHIFT, dim=1
        )[:, :history_steps]
        history_state_10hz = history_state_10hz.unsqueeze(1).repeat(
            1, num_rollouts, 1
        )
        assert future_state_10hz.ndim == 3
        assert future_state_10hz.shape[:2] == (pred_traj.shape[0], num_rollouts)
        visualization_rollouts["pred_state"] = torch.cat(
            (history_state_10hz, future_state_10hz), dim=2
        )[:, 0]

    return visualization_rollouts
