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

from src.rosettasim.eval.rte.preprocess import AGENT_STATE, AGENT_SHAPE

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

def get_smart_agent_state_validate_2(ego_mask: torch.Tensor, smart_pred_traj: torch.Tensor, agent_batch: torch.Tensor, pl2seed_radius=75):
    '''
    Args:
        ego_mask: [n_agent], bool mask indicating the ego agent.
        smart_pred_traj: [n_agent, n_rollout, n_step, 2] Predicted trajectories.
        agent_batch: [n_agent], int Batch indices.
    Returns:
        smart_pred_state: [n_agent, n_rollout, n_step//SHIFT], long. The state in token style (downsampled).
        smart_valid: [n_agent, n_rollout, n_step//SHIFT], long. The validity in token style (downsampled).
        smart_pred_state_origin: [n_agent, n_rollout, n_step], long. The state in original resolution.
        smart_valid_origin: [n_agent, n_rollout, n_step], long. The validity in original resolution.
    '''
    # Retrieve indices from global AGENT_STATE
    enter_idx = int(AGENT_STATE.index('enter'))
    exit_idx = int(AGENT_STATE.index('exit'))
    invalid_idx = int(AGENT_STATE.index('invalid'))
    valid_idx = int(AGENT_STATE.index('valid'))

    def _compute_state(valid_mask):
        state = torch.ones_like(valid_mask, dtype=torch.long) * invalid_idx
        state[valid_mask] = valid_idx

        # Flatten strictly to 2D [Batch*Rollout, Time]
        orig_shape = valid_mask.shape
        T = orig_shape[-1]
        flat_valid = valid_mask.view(-1, T)
        flat_state = state.view(-1, T)

        # 4. Enter / Exit Logic borrow from infgen tokenization
        bos_index = torch.argmax(flat_valid.long(), dim=1)
        eos_index = T - 1 - torch.argmax(torch.flip(flat_valid.long(), dims=[1]), dim=1)
        step_index = torch.arange(T, device=state.device).unsqueeze(0)

        flat_state[step_index == bos_index.unsqueeze(1)] = enter_idx
        flat_state[step_index == eos_index.unsqueeze(1)] = exit_idx
        mask_outside = (step_index < bos_index.unsqueeze(1)) | (step_index > eos_index.unsqueeze(1))
        flat_state[mask_outside] = invalid_idx
        
        # ! IMPORTANT: if the last step is exit token, should convert it back to valid token
        flat_state[flat_state[:, -1] == exit_idx, -1] = valid_idx
        
        return flat_state.view(orig_shape)

    # -------------------------------------------------------------------------
    # 1. Distance Calculation (Full Resolution)
    # -------------------------------------------------------------------------
    
    # Broadcast ego trajectory to match the shape of all agents
    ego_pred_traj_boardcasted = smart_pred_traj[ego_mask][agent_batch]
    
    # Calculate Euclidean distance between each agent and the ego agent
    # Shape: [n_agent, n_rollout, n_step]
    others2ego_distance = torch.norm(smart_pred_traj - ego_pred_traj_boardcasted, p=2, dim=-1)

    # Determine basic validity mask based on radius R (Full Resolution)
    # True if D_t <= R, False otherwise
    is_fov_valid_full = others2ego_distance <= pl2seed_radius 
    is_fov_valid_full[ego_mask] = True

    # -------------------------------------------------------------------------
    # 2. Original Resolution Outputs
    # -------------------------------------------------------------------------
    smart_pred_state_origin = _compute_state(is_fov_valid_full)
    smart_valid_origin = torch.ones_like(smart_pred_state_origin) * invalid_idx
    smart_valid_origin[is_fov_valid_full] = valid_idx

    # -------------------------------------------------------------------------
    # 3. Downsampling (SHIFT) - Logic Applied After Shifting
    # -------------------------------------------------------------------------
    token_shift = 5
    # Calculate residual steps that do not fit into the SHIFT window
    res = smart_pred_traj.shape[2] % token_shift
    
    # Truncate and downsample the validity mask
    # If res > 0, we drop the last few steps to ensure divisibility by SHIFT
    if res > 0:
        is_fov_valid_shifted = is_fov_valid_full[..., :-res][..., ::token_shift]
    else:
        is_fov_valid_shifted = is_fov_valid_full[..., ::token_shift]

    smart_pred_state = _compute_state(is_fov_valid_shifted)
    smart_valid = torch.ones_like(smart_pred_state) * invalid_idx
    smart_valid[is_fov_valid_shifted] = valid_idx

    return smart_pred_state, smart_valid, smart_pred_state_origin, smart_valid_origin







def get_scenario_long_term_rollouts(
        data,
        smart_pred_traj: Tensor,
        smart_pred_z: Tensor,
        smart_pred_head: Tensor,
        squeeze_first_rollout: bool = False,
):
    '''
    convert the smart pred to rollout dict used in infgen eval
    '''
    agent_shape_from_data = data['agent']['shape']
    agent_type_from_data = data['agent']['type']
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

    hist_slice_index = submission_specs.CURRENT_TIME_INDEX+1
    # to formulate the rollout dict we need to add first 11 steps (1.1s) historical data
    hist_traj_concat = agent_position_from_data[:,:hist_slice_index, :2].unsqueeze(1).repeat(1, num_rollout, 1, 1)  # [n_agent, 1, 11, 2] -> [n_agent, n_rollout, 11, 2]
    hist_z_concat = agent_position_from_data[:,:hist_slice_index, 2].unsqueeze(1).repeat(1, num_rollout, 1)  # [n_agent, 1, 11] -> [n_agent, n_rollout, 11]
    hist_head_concat = agent_heading_from_data[:, :hist_slice_index].unsqueeze(1).repeat(1, num_rollout, 1)  # [n_agent, 1, 11] -> [n_agent, n_rollout, 11]

    smart_pred_traj = torch.cat([hist_traj_concat, smart_pred_traj], dim=2)  # [n_agent, n_rollout, n_step+11, 2]
    smart_pred_z = torch.cat([hist_z_concat, smart_pred_z], dim=2)  # [n_agent, n_rollout, n_step+11]
    smart_pred_head = torch.cat([hist_head_concat, smart_pred_head], dim=2)  # [n_agent, n_rollout, n_step+11]

    ego_mask = agent_role_from_data[...,0] # [n_agent], bool

    smart_pred_state, _, _, smart_valid = get_smart_agent_state_validate_2(ego_mask, smart_pred_traj, agent_batch_from_data)  # [n_agent, n_rollout, n_step], [n_agent, n_rollout, n_step], bool
    # #! debug patch for history state, set enter into 1 and exit into 0

    # debug get the number of each state
    # for i, state in enumerate(AGENT_STATE):
    #     num_state = (smart_pred_state == i).sum().item()
    #     print(f'state: {state}, num: {num_state}')
    token_shift = 5
    # ! make sure the length after slicing is divisible by SHIFT, will drop the last few steps if not
    res = smart_valid.shape[-1] % token_shift

    if squeeze_first_rollout:
        # ! This part is for visualization purpose
        # pred_state = smart_pred_state[...,:-res][...,0,::SHIFT]
        # token_pos = smart_pred_traj[...,:-res, :][...,0,::SHIFT,:]
        # token_head = smart_pred_head[...,:-res][...,0,::SHIFT]
        pred_state = smart_pred_state[...,0,:]
        token_pos = smart_pred_traj[...,:-res, :][...,0,:,:]
        token_head = smart_pred_head[...,:-res][...,0,:]
        rollouts = dict(
        _scenario_id=scenario_id_from_data,
        scenario_id=get_scenario_id_int_tensor(scenario_id_from_data, device),
        agent_id=agent_id_from_data,                         # [n_agent, ]
        agent_batch=agent_batch_from_data,                                                                  # [n_agent]
        pred_traj=smart_pred_traj[:,0,...],                                                                # [n_agent, n_rollout, n_step+11, 2] 
        pred_z=smart_pred_z[:,0,...],                                                                      # [n_agent, n_rollout, n_step+11]
        pred_head=smart_pred_head[:,0,...],                                                                # [n_agent, n_rollout, n_step+11]
        pred_shape=agent_shape_from_data,             # [n_agent, 3]
        pred_type=agent_type_from_data,                # [n_agent]
        pred_state=pred_state,                                             # [n_agent, n_rollout, (n_step+11) // shift]
        pred_valid=smart_valid[...,0,:],                                                                   # [n_agent, n_rollout, n_step+11]
        token_pos = token_pos,                                 # (num_agent, num_rollout, (n_step+11) // shift, 2) here 
        token_head = token_head,                                # (num_agent, num_rollout, (n_step+11) // shift) here
        tfrecord_path=tfpath_from_data[0],                                                             # is a list of paths
        av_id = agent_id_from_data[ego_mask].cpu().tolist()[0],                                                        # should be a lits of int
        )    
    else:
        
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
        token_pos = smart_pred_traj[...,:-res, :][...,::token_shift,:],                                 # (num_agent, num_rollout, (n_step+11) // shift, 2) here 
        token_head = smart_pred_head[...,:-res][...,::token_shift],                                # (num_agent, num_rollout, (n_step+11) // shift) here
        tfrecord_path=tfpath_from_data,                                                             # is a list of paths
        av_id = agent_id_from_data[ego_mask].cpu().tolist(),                                                        # should be a lits of int
        )
    return rollouts
