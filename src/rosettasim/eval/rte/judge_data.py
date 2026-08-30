import torch
import torch.nn.functional as F
import numpy as np

from typing import List
from src.rosettasim.data.constants import AGENT_SHAPE
from src.rosettasim.third_party import require_scenario_dreamer

require_scenario_dreamer()
from scenario_dreamer.utils.data_container import ScenarioDreamerData
from scenario_dreamer.utils.data_helpers import normalize_scene


# Keep the preprocessing encoding local so judge inference does not import the
# TensorFlow-based preprocessing entrypoint.
_CENTERLINE_POINT_TYPE = 16

def migrate_edge_types(
    edge_index_lane_to_lane_t: torch.Tensor,
    valid_poly_types: torch.Tensor,
    num_lanes: int
    ):
    """
    Migrates sparse edge indices and types to a dense representation covering all possible edges.

    Args:
        edge_index_lane_to_lane_t (torch.Tensor): Sparse edge indices, shape (2, N).
        valid_poly_types (torch.Tensor): Corresponding types for the sparse edges, shape (N,).
        num_lanes (int): The total number of lanes in the graph.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - l2l_index (torch.Tensor): A complete index of all possible edges, shape (2, num_lanes * num_lanes).
            - l2l_type (torch.Tensor): The corresponding types for the complete index, shape (num_lanes * num_lanes,).
    """
    device = edge_index_lane_to_lane_t.device
    # 1. Create the complete edge index l2l_index (from 0->0, 0->1, ..., to (N-1)->(N-1))
    # Use torch.meshgrid to generate all possible source and destination node combinations.
    src, dst = torch.meshgrid(
        torch.arange(num_lanes),
        torch.arange(num_lanes),
        indexing='ij'
    )
    l2l_index = torch.stack([src.flatten(), dst.flatten()])
    
    # 2. Initialize the complete type table l2l_type with a default type of 0 (non-existent edge).
    # Use long for types as they are categorical.
    l2l_type = torch.zeros(num_lanes * num_lanes, dtype=torch.long, device=device)

    # 3. Set the type for all self-loops to 5.
    # The 1D index for a self-loop (i, i) after flattening is i * num_lanes + i.
    self_loop_indices = torch.arange(num_lanes) * num_lanes + torch.arange(num_lanes)
    l2l_type[self_loop_indices] = 5

    # 4. Map the types from edge_index_lane_to_lane_t.
    # This will overwrite the types for edges that are also self-loops, which is the desired priority.
    # First, calculate the 1D flat indices for the existing sparse edges in l2l_type.
    flat_indices_for_existing_edges = \
        edge_index_lane_to_lane_t[0] * num_lanes + edge_index_lane_to_lane_t[1]

    # Then, use these 1D indices to place the values from valid_poly_types into the correct positions in l2l_type.
    l2l_type[flat_indices_for_existing_edges] = valid_poly_types.long()
    
    return l2l_index, l2l_type

def map_motion2SD(
    # map
    pts2poly_edge_index: torch.Tensor,
    map_pts: torch.Tensor,
    poly2poly_edge_index: torch.Tensor,
    poly2poly_type: torch.Tensor,
    map_validate_mask: torch.Tensor,
    # agent
    pred_head, 
    pred_pos, 
    pred_type, 
    pred_state,
    dt=0.1,
    num_points_per_line: int = 20,
    normalize=False,
    cfg = None
    ) -> List[ScenarioDreamerData]:
    """
    Converts infgen style data into SD style data for each timestep.
    The input is recommended to be transformed into an ego-coordinate system and cropped first.
    #  how the SD data format get assembled
    d = ScenarioDreamerData()
    d['idx'] = idx
    d['num_lanes'] = num_lanes 
    d['num_agents'] = num_agents
    d['lg_type'] = lg_type #! should be all zero
    d['agent'].x = from_numpy(agent_states)  #! (num_agent, 7)
    d['agent'].type = from_numpy(agent_types) #! 0 for veh; 1 for ped; 2 for cycle, the first row should be egoveh, onehot
    d['lane'].x = from_numpy(road_points)  #! (number lines, 20, 2)
    d['lane'].partition_mask = from_numpy(lane_partition_mask) #! np.zeros(num_lanes).astype(bool)
    d['num_agents_after_origin'] = num_agents_after_origin #! 0 since no partition
    d['num_lanes_after_origin'] = num_lanes_after_origin #! 0 since no partition

    # Assuming edge_index tensors for different edge types
    d['lane', 'to', 'lane'].edge_index = edge_index_lane_to_lane #! (2, number lines**2)
    d['lane', 'to', 'lane'].type = torch.from_numpy(road_connection_types)
    d['agent', 'to', 'agent'].edge_index = edge_index_agent_to_agent #! (2, num_agents**2)
    d['lane', 'to', 'agent'].edge_index = edge_index_lane_to_agent #! (2, num_agents*num_lanes)
    d['lane', 'to', 'lane'].encoder_mask = l2l_mask #! be ones since no partition
    d['lane', 'to', 'agent'].encoder_mask = l2a_mask #! be ones since no partition
    d['agent', 'to', 'agent'].encoder_mask = a2a_mask #! be ones since no partition

    Args:
        pts2poly_edge_index (torch.Tensor): Edge index mapping points to polygons, shape   (2, num_map_pts).
        map_pts (torch.Tensor): Map point coordinates over time, shape                     (num_map_pts, time_steps, 2).
        poly2poly_edge_index (torch.Tensor): Edge index for polygon connectivity, shape    (2, num_valid_edges).
        poly2poly_type (torch.Tensor): Type for each polygon-to-polygon edge, shape        (num_valid_edges,).
        map_validate_mask (torch.Tensor): Boolean mask for valid map points, shape         (num_map_pts, time_steps).
        num_points_per_line (int): The number of points each lane line should contain. Defaults to 20.

        pred_head: torch.Tensor (num_agents, timestep)
        pred_pos: torch.Tensor (num_agents, timestep, 2)
        pred_type: torch.Tensor (num_agents,)
        pred_state: torch.Tensor bool # (num_agent, timestep)
    Returns:
        List[ScenarioDreamerData]: A list of ScenarioDreamerData objects, one for each timestep.
    """
    device = pred_pos.device
    assert (normalize==False) or (normalize==True and cfg is not None), "If normalize is True, cfg must be provided."
    num_time_steps = map_pts.shape[1]
    batch_data = []
    assert(pred_type.max()<=2)#! only the agents type should included not seed 
    # make sure the shape is fine
    if pred_pos.shape[1] < 2:
        raise ValueError('The time is not long enough')

    # calculate diff (pos[t] - pos[t-1])
    pos_diff = torch.diff(pred_pos, dim=1)
    
    # t=1~t=T
    velocity_vector = pos_diff / dt
    # (num_a, num_time_steps-1)
    # # The first is zero
    # zero_velocity_first_step = torch.zeros_like(pred_pos[:, :1, :])
    speed = torch.linalg.norm(velocity_vector, dim=2)
    speed = torch.concatenate([torch.zeros_like(speed[:,:1]),speed],dim=-1)
    # start from 1 to match with speed
    for t in range(1, num_time_steps):
        valid_agent_mask_t = pred_state[:, t]
        # formating agent first
        head_, pos_ = pred_head[:,t][valid_agent_mask_t], pred_pos[:,t][valid_agent_mask_t]
        num_agent = pos_.shape[0]
        agent_states = torch.zeros(num_agent, 7)
        #  x, y
        agent_states[...,:2] = pos_
        # speed
        agent_states[...,2] = speed[:,t][valid_agent_mask_t]
        # agent_states[...,2] = 0
        # cos, sin
        agent_states[...,3], agent_states[...,4] = torch.cos(head_), torch.sin(head_)
        # L, W
        agent_states[...,5:7][pred_type[valid_agent_mask_t]==0] = torch.Tensor(AGENT_SHAPE['vehicle'][:2])
        agent_states[...,5:7][pred_type[valid_agent_mask_t]==1] = torch.Tensor(AGENT_SHAPE['pedstrain'][:2])
        agent_states[...,5:7][pred_type[valid_agent_mask_t]==2] = torch.Tensor(AGENT_SHAPE['cyclist'][:2])

        # 1. Filter points and their edges for the current timestep
        valid_point_mask_t = map_validate_mask[:, t]
        map_pts_t = map_pts[:, t, :]
        
        valid_map_pts_t = map_pts_t[valid_point_mask_t]
        
        original_indices_to_keep = torch.where(valid_point_mask_t)[0]
        if original_indices_to_keep.shape[0] == 0:
            # If no valid points, create an empty data object and continue
            batch_data.append(ScenarioDreamerData())
            continue

        old_to_new_idx_map = -torch.ones(map_pts.shape[0], dtype=torch.long, device=device)
        old_to_new_idx_map[original_indices_to_keep] = torch.arange(original_indices_to_keep.shape[0]).to(device)
        

        edge_mask = torch.isin(pts2poly_edge_index[0], original_indices_to_keep)
        filtered_edges = pts2poly_edge_index[:, edge_mask]
        
        remapped_point_indices = old_to_new_idx_map[filtered_edges[0]]
        point_to_polygon_edges_t = torch.stack([remapped_point_indices, filtered_edges[1]])
         
        # 2. Group points by polygon and resample
        polygon_ids_t = torch.unique(point_to_polygon_edges_t[1])
        polygon_id_to_idx_t = {pid.item(): i for i, pid in enumerate(polygon_ids_t)}
        
        lines_points_list_t = []
        for polygon_id in polygon_ids_t:
            point_indices = point_to_polygon_edges_t[0][point_to_polygon_edges_t[1] == polygon_id]
            line_points = valid_map_pts_t[point_indices]
            lines_points_list_t.append(line_points)
            
        resampled_lines_t = []
        for line_points in lines_points_list_t:
            if line_points.shape[0] < 2:
                resampled_line = torch.zeros(num_points_per_line, 2, dtype=line_points.dtype, device=device)
            else:
                line_for_interp = line_points.t().unsqueeze(0)
                resampled_line_interp = F.interpolate(
                    line_for_interp, size=num_points_per_line, mode='linear', align_corners=True
                )
                resampled_line = resampled_line_interp.squeeze(0).t()
            resampled_lines_t.append(resampled_line)

        if not resampled_lines_t:
            road_points_t = torch.empty(0, num_points_per_line, 2)
        else:
            road_points_t = torch.stack(resampled_lines_t)
            
        num_lanes_t = road_points_t.shape[0]
        
        # 3. Filter and remap polygon-to-polygon edges
        # Only keep edges where both polygons are valid in the current timestep
        poly_edge_mask_u = torch.isin(poly2poly_edge_index[0], polygon_ids_t)
        poly_edge_mask_v = torch.isin(poly2poly_edge_index[1], polygon_ids_t)
        valid_poly_edge_mask = poly_edge_mask_u & poly_edge_mask_v
        
        valid_poly_edges = poly2poly_edge_index[:, valid_poly_edge_mask]
        valid_poly_types = poly2poly_type[valid_poly_edge_mask]

        edge_index_lane_to_lane_t = valid_poly_edges.clone().apply_(lambda x: polygon_id_to_idx_t.get(x, -1))
        
        #! for GPU tensor that has no apply_ function
        # lookup = torch.full((max(polygon_ids_t.max().item()+1, valid_poly_edges.max().item()+1),), -1, dtype=torch.long, device=valid_poly_edges.device)
        # for pid, idx in polygon_id_to_idx_t.items():
        #     lookup[pid] = idx
        # edge_index_lane_to_lane_t = lookup[valid_poly_edges]

        # for normalize
        if normalize:
            agent_states,road_points_t = normalize_scene(
                agent_states, 
                road_points_t,
                fov=cfg.fov,
                min_speed=cfg.min_speed,
                max_speed=cfg.max_speed,
                min_length=cfg.min_length,
                max_length=cfg.max_length,
                min_width=cfg.min_width,
                max_width=cfg.max_width,
                min_lane_x=cfg.min_lane_x,
                min_lane_y=cfg.min_lane_y,
                max_lane_x=cfg.max_lane_x,
                max_lane_y=cfg.max_lane_y)

        # 4. Construct ScenarioDreamerData object for the timestep
        d = ScenarioDreamerData()
        d['num_lanes'] = num_lanes_t
        
        d['num_agents'] = agent_states.shape[0]
        d['lg_type'] = 0 #! should be all zero
        d['agent'].x = agent_states #! (num_agent, 7)
        d['agent'].type = F.one_hot(pred_type[valid_agent_mask_t].long(), num_classes=3) #! 0 for veh; 1 for ped; 2 for cycle, the first row should be egoveh, onehot
        
        d['lane'].x = road_points_t
        d['lane'].partition_mask = torch.zeros(num_lanes_t, dtype=torch.bool, device=device) #! np.zeros(num_lanes).astype(bool)
        d['num_agents_after_origin'] = 0 #! 0 since no partition
        d['num_lanes_after_origin'] = 0 #! 0 since no partition    
        # the edge should be reorganize here
        # (2, num_lanes**2)
        l2l_index, l2l_type = migrate_edge_types(
            edge_index_lane_to_lane_t=edge_index_lane_to_lane_t,
            valid_poly_types=valid_poly_types,
            num_lanes=num_lanes_t)

        d['lane', 'to', 'lane'].edge_index = l2l_index
        d['lane', 'to', 'lane'].type = F.one_hot(l2l_type.long(), num_classes=6) #! in SD is none; pred; succ; left; right; self. basically we don't have self here``
        # import pdb;pdb.set_trace()
        # Add placeholder agent and mask info as per the example
        # should be like (2 , numagents**2), 0,0,0,0,1,1,1,1,2,2,2,2... and 0,1,2,3, 0,1,2,3...
        a2a_index = torch.cartesian_prod(torch.arange(num_agent), torch.arange(num_agent)).t()
        a2l_index = torch.cartesian_prod(torch.arange(num_lanes_t), torch.arange(num_agent)).t()
        d['agent', 'to', 'agent'].edge_index = a2a_index
        d['lane', 'to', 'agent'].edge_index = a2l_index

        d['lane', 'to', 'lane'].encoder_mask = torch.ones(l2l_index.shape[1], device=device).bool()
        d['lane', 'to', 'agent'].encoder_mask = torch.ones(a2l_index.shape[1], device=device).bool()
        d['agent', 'to', 'agent'].encoder_mask = torch.ones(a2a_index.shape[1], device=device).bool()
        if num_lanes_t == 0 or num_agent == 0:
            batch_data.append(None)
        else:
            batch_data.append(d)
        
    return batch_data

def transform_to_ego_frame_torch(agents_local_pos, sdc_index, map_global_pts):
    """
    Batch transform global frame map points and agent trajectories to the ego vehicle's local frame.
    The transformation is based on the ego vehicle's state at the first time step (t=0).
    All inputs and outputs are torch.Tensors.

    Args:
        agents_local_pos (torch.Tensor): States of N agents over T time steps in the global frame 
                                         (x, y, heading_rad), shape (N, T, 3).
        sdc_index (int): The row index of the ego vehicle (SDC) in the agents_local_pos tensor.
        map_global_pts (torch.Tensor): Coordinates of M map points in the global frame (x, y), shape (M, 2).

    Returns:
        tuple: A tuple containing the transformed tensors (ego_frame_agents, ego_frame_map).
            - ego_frame_agents (torch.Tensor): Trajectories of N-1 other agents in the ego vehicle's local frame, 
                                             shape (N-1, T, 3).
            - ego_frame_map (torch.Tensor): Coordinates of M map points in the ego vehicle's local frame, shape (M, T ,2).
    """
    # --- 1. Extract ego vehicle state at t=0 and other agents' full trajectories ---
    # Ego state at each timestep
    # (1, time, 2)
    ego_pos = agents_local_pos[sdc_index:sdc_index+1, :, :2]
    len_time = ego_pos.shape[1]
    
    # (1, time)
    ego_heading_rad = agents_local_pos[sdc_index:sdc_index+1, :, 2] - torch.pi/2
    # adding torch.pi/2 here is to making ego pointing upward, align with SD
    # --- 2. Construct the rotation matrix from ego's state ---
    cos_theta = ego_heading_rad.cos()
    # 1, time
    sin_theta = ego_heading_rad.sin()
    # 1, time
    
    rotation_matrix = torch.zeros(1, len_time, 2, 2, device=ego_pos.device)

    # R = [[cos(theta),  sin(theta)],
    #      [-sin(theta), cos(theta)]]

    rotation_matrix[...,0,0] = cos_theta.clone()
    rotation_matrix[...,0,1] = -sin_theta.clone()
    rotation_matrix[...,1,0] = sin_theta.clone()
    rotation_matrix[...,1,1] = cos_theta.clone()
    # (1, time, 2, 2)
    # --- 3. Transform other agents' trajectories (batch operation) ---
    
    # Translate: move the origin to the ego vehicle's position at t=0
    # Broadcasting: (N, T, 2) - (1, T, 2)
    translated_agents_pos = agents_local_pos[:, :, :2] - ego_pos[:, :, :2]
    
    # Rotate: apply the rotation matrix to all points in the trajectories
    # We reshape to perform a single matrix multiplication

    ego_frame_agents_pos = (torch.transpose(rotation_matrix, 2, 3) @ translated_agents_pos.unsqueeze(-1)).squeeze(-1)

    # Transform heading: subtract ego heading at t=0 from all headings in the trajectories
    # Broadcasting: (N-1, T) - (scalar)
    ego_frame_agents_heading = agents_local_pos[:, :, 2] - ego_heading_rad
    # Normalize heading to the range [-pi, pi]
    ego_frame_agents_heading = (ego_frame_agents_heading + torch.pi) % (2 * torch.pi) - torch.pi

    
    # Combine agent positions and headings
    ego_frame_agents = torch.cat([ego_frame_agents_pos, ego_frame_agents_heading.unsqueeze(-1)], dim=-1)

    # --- 4. Transform map points (using ego's t=0 state) ---
    # Translate: (M, T ,2) - (1, T ,2)

    translated_map_pts = map_global_pts.unsqueeze(1).repeat(1, len_time, 1) - ego_pos
    # Rotate
    # ego_frame_map = translated_map_pts @ rotation_matrix.T
    ego_frame_map = (torch.transpose(rotation_matrix, 2, 3) @ translated_map_pts.unsqueeze(-1)).squeeze(-1)
    return ego_frame_agents, ego_frame_map


def crop_into_fov(ego_framed_agents, ego_frame_map, fov=64):
    '''
    args:
        inputs:
            ego_framed_agents: torch.Tensor (N, T, 3)
            ego_frame_map: torch.Tensor (M, T, 2)
            fov: int # the length of bbox
        outputs:
            a2e_oor_mask: torch.Tensor bool (N, T)
            m2e_oor_mask: torch.Tensor bool (M, T)
    '''
    
    # (N, T)
    a2e_oor_mask = torch.logical_or( torch.abs(ego_framed_agents[...,0]) > fov/2, torch.abs(ego_framed_agents[...,1]) > fov/2
                                     )
    # (M, T)
    m2e_oor_mask = torch.logical_or( torch.abs(ego_frame_map[...,0]) > fov/2, torch.abs(ego_frame_map[...,1]) > fov/2
                                     )

    return a2e_oor_mask, m2e_oor_mask

try:
    from ops.map_motion2sd.map_motion2sd_cpp import (
        map_motion2SD as map_motion2SD_fast,
    )
except ImportError:
    def map_motion2SD_fast(**kwargs):
        del kwargs
        raise RuntimeError(
            "map_motion2sd native extension is missing. Build it with "
            "`cd ops/map_motion2sd && python setup.py build_ext --inplace`."
        )
print("Successfully imported C++ implementation of map_motion2SD.")
CPP_AVAILABLE = True

def policy_out2SD_in(
        pred_pos,
        pred_heading,
        scenario_data,
        # policy_data,
        #! to altern policy data
        av_index,
        log_valid_mask,
        pred_type,
        #! end altern
        normalize = False,
        cfg_dataset = None
):
    '''
    for those data that does not have the validate SD format, we will place a None into that place
    args:
        inputs:
            pred_pos: torch.Tensor (num_agents, time, 2)
            pred_heading: torch.Tensor (num_agents, time)
            scenario_data: dict
            policy_data: dict
        outputs:
            batch_data: List[ScenarioDreamerData] length time

    '''
    device = pred_pos.device
    time_step = pred_pos.shape[1]

    dummy_ = torch.concatenate((pred_pos, pred_heading.unsqueeze(-1)), dim=-1).to(device)

    # av_index=int(torch.where(policy_data['agent']['role'][...,0]==True)[0])

    ego_frame_agents, ego_frame_map = transform_to_ego_frame_torch(dummy_,av_index,scenario_data['map_point']['position'][...,:2])


    a_m, e_m = crop_into_fov(ego_frame_agents, ego_frame_map)

    centerline_mask = (
        scenario_data['map_point']['type'] == _CENTERLINE_POINT_TYPE
    )

    # reconstruct map data into (M, T, 3) x, y, vali_mask
    ego_frame_map = torch.concatenate((ego_frame_map, 
                                    torch.logical_and(
                                        ~e_m.unsqueeze(-1), centerline_mask.reshape(-1,1,1).repeat(1, time_step, 1)
                                    )), dim=-1)
    
    # smart_pred_state = torch.logical_and(
    #     policy_data['agent']['valid_mask'][:,-time_step:],
    #     ~a_m
    # )
    smart_pred_state = torch.logical_and(
        log_valid_mask[:,-time_step:],
        ~a_m
    )
    # swap the ego into the frist row as described SD as well as mask
    ego_frame_agents[[0, av_index]] = ego_frame_agents[[av_index, 0]]
    smart_pred_state[[0, av_index]] = smart_pred_state[[av_index, 0]]

    # policy_data['agent']['type'][[0, av_index]] = policy_data['agent']['type'][[av_index, 0]]
    # pred_type_tensor_for_cpp = policy_data['agent']['type']
    pred_type[[0, av_index]] = pred_type[[av_index, 0]]
    pred_type_tensor_for_cpp = pred_type
    if pred_type_tensor_for_cpp.dim() > 1:
        pred_type_tensor_for_cpp = pred_type_tensor_for_cpp.argmax(dim=-1)
    # import time
    # start_time = time.time()

    def _to_numpy(tensor, dtype=None):
        arr = tensor.detach().cpu().numpy()
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr

    map_motion_data_ = map_motion2SD_fast(
        pts2poly_edge_index=_to_numpy(scenario_data['map_point', 'to', 'map_polygon']['edge_index'], np.int64),
        map_pts=_to_numpy(ego_frame_map[..., :2], np.float64),
        poly2poly_edge_index=_to_numpy(scenario_data['map_polygon', 'to', 'map_polygon']['edge_index'], np.int64),
        poly2poly_type=_to_numpy(scenario_data['map_polygon', 'to', 'map_polygon']['type'], np.int64),
        map_validate_mask=_to_numpy(ego_frame_map[..., -1].bool(), np.uint8),
        pred_head=_to_numpy(ego_frame_agents[..., -1], np.float64),
        pred_pos=_to_numpy(ego_frame_agents[..., :2], np.float64),
    pred_type=_to_numpy(pred_type_tensor_for_cpp, np.int64),
        pred_state=_to_numpy(smart_pred_state, np.uint8)
    )
    # print(f"map_motion2SD_fast took {time.time() - start_time} seconds")
    # refomat into SD data, should not takes too long? I suppose :)
    batch_data = []
    # tt = time.time()
    for data in map_motion_data_:
        if data['num_lanes']==0 or data['num_agents']==0 or not data.get('valid', False):
            batch_data.append(None)
            continue

        agent_x = torch.from_numpy(np.asarray(data['agent']['x'], dtype=np.float32))
        agent_type_tensor = torch.from_numpy(np.asarray(data['agent']['type'], dtype=np.int64)).long()
        lane_x = torch.from_numpy(np.asarray(data['lane']['x'], dtype=np.float32))
        lane_partition_mask = torch.from_numpy(np.asarray(data['lane']['partition_mask'], dtype=bool)).to(torch.bool)

        lane_to_lane_edge_index = torch.from_numpy(np.asarray(data["['lane', 'to', 'lane']"]['edge_index'], dtype=np.int64)).long()
        lane_to_lane_type = torch.from_numpy(np.asarray(data["['lane', 'to', 'lane']"]['type'], dtype=np.int64)).long()
        lane_to_lane_mask = torch.from_numpy(np.asarray(data["['lane', 'to', 'lane']"]['encoder_mask'], dtype=bool)).to(torch.bool)

        lane_to_agent_edge_index = torch.from_numpy(np.asarray(data["['lane', 'to', 'agent']"]['edge_index'], dtype=np.int64)).long()
        lane_to_agent_mask = torch.from_numpy(np.asarray(data["['lane', 'to', 'agent']"]['encoder_mask'], dtype=bool)).to(torch.bool)

        agent_to_agent_edge_index = torch.from_numpy(np.asarray(data["['agent', 'to', 'agent']"]['edge_index'], dtype=np.int64)).long()
        agent_to_agent_mask = torch.from_numpy(np.asarray(data["['agent', 'to', 'agent']"]['encoder_mask'], dtype=bool)).to(torch.bool)

        if normalize:
            agent_x, lane_x = normalize_scene(
                agent_x,
                lane_x,
                fov=cfg_dataset.fov,
                min_speed=cfg_dataset.min_speed,
                max_speed=cfg_dataset.max_speed,
                min_length=cfg_dataset.min_length,
                max_length=cfg_dataset.max_length,
                min_width=cfg_dataset.min_width,
                max_width=cfg_dataset.max_width,
                min_lane_x=cfg_dataset.min_lane_x,
                min_lane_y=cfg_dataset.min_lane_y,
                max_lane_x=cfg_dataset.max_lane_x,
                max_lane_y=cfg_dataset.max_lane_y)

        d = ScenarioDreamerData()
        d['num_lanes'] = data['num_lanes']
        d['num_agents'] = data['num_agents']
        d['lg_type'] = 0 #! should be all zero
        d['agent'].x = agent_x #! (num_agent,
        d['agent'].type = agent_type_tensor #! 0 for veh; 1 for ped; 2 for cycle, the first row should be egoveh, onehot
        d['lane'].x = lane_x
        d['lane'].partition_mask = lane_partition_mask #! np.zeros(num_lanes).astype(bool)
        d['num_agents_after_origin'] = data['num_agents_after_origin'] #! 0 since no partition
        d['num_lanes_after_origin'] = data['num_lanes_after_origin'] #
        d['lane', 'to', 'lane'].edge_index = lane_to_lane_edge_index
        d['lane', 'to', 'lane'].type = lane_to_lane_type
        d['agent', 'to', 'agent'].edge_index = agent_to_agent_edge_index
        d['lane', 'to', 'agent'].edge_index = lane_to_agent_edge_index
        d['lane', 'to', 'lane'].encoder_mask = lane_to_lane_mask
        d['lane', 'to', 'agent'].encoder_mask = lane_to_agent_mask
        d['agent', 'to', 'agent'].encoder_mask = agent_to_agent_mask
        batch_data.append(d)
    return batch_data
    # return map_motion2SD(
    #     scenario_data[ 'map_point', 'to', 'map_polygon']['edge_index'],
    #     ego_frame_map[...,:2],
    #     scenario_data['map_polygon', 'to', 'map_polygon']['edge_index'],
    #     scenario_data['map_polygon', 'to', 'map_polygon']['type'],
    #     ego_frame_map[...,-1].bool(),
    #     ego_frame_agents[...,-1],
    #     ego_frame_agents[...,:2],
    #     policy_data['agent']['type'],
    #     smart_pred_state,
    #     normalize = normalize,
    #     cfg = cfg_dataset
    # )
    

'''

    map_motion_data_ = map_motion2SD_fast(
        pts2poly_edge_index = scenario_data[ 'map_point', 'to', 'map_polygon']['edge_index'],
        map_pts = ego_frame_map[...,:2],
        poly2poly_edge_index = scenario_data['map_polygon', 'to', 'map_polygon']['edge_index'],
        poly2poly_type = scenario_data['map_polygon', 'to', 'map_polygon']['type'],
        map_validate_mask = ego_frame_map[...,-1].bool(),
        pred_head = ego_frame_agents[...,-1],
        pred_pos = ego_frame_agents[...,:2],
        pred_type = policy_data['agent']['type'],
        pred_state = smart_pred_state
    )
    # refomat into SD data, should not takes too long? I suppose :)
    batch_data = []
    for data in map_motion_data_:
        if data['num_lanes']==0 or data['num_agents']==0:
            batch_data.append(None)
            continue
        if normalize:
            data['agent']['x'],data['lane']['x'] = normalize_scene(
                data['agent']['x'], 
                data['lane']['x'],
                fov=cfg_dataset.fov,
                min_speed=cfg_dataset.min_speed,
                max_speed=cfg_dataset.max_speed,
                min_length=cfg_dataset.min_length,
                max_length=cfg_dataset.max_length,
                min_width=cfg_dataset.min_width,
                max_width=cfg_dataset.max_width,
                min_lane_x=cfg_dataset.min_lane_x,
                min_lane_y=cfg_dataset.min_lane_y,
                max_lane_x=cfg_dataset.max_lane_x,
                max_lane_y=cfg_dataset.max_lane_y)        
        
        d = ScenarioDreamerData()
        d['num_lanes'] = data['num_lanes']
        d['num_agents'] = data['num_agents']
        d['lg_type'] = 0 #! should be all zero
        d['agent'].x = data['agent']['x'] #! (num_agent,
        d['agent'].type = data['agent']['type'] #! 0 for veh; 1 for ped; 2 for cycle, the first row should be egoveh, onehot
        d['lane'].x = data['lane']['x']
        d['lane'].partition_mask = data['lane']['partition_mask'] #! np.zeros(num_lanes).astype(bool)
        d['num_agents_after_origin'] = data['num_agents_after_origin'] #! 0 since no partition
        d['num_lanes_after_origin'] = data['num_lanes_after_origin'] #
        d['lane', 'to', 'lane'].edge_index = data["['lane', 'to', 'lane']"]['edge_index']
        d['lane', 'to', 'lane'].type = data["['lane', 'to', 'lane']"]['type']
        d['agent', 'to', 'agent'].edge_index = data["['agent', 'to', 'agent']"]['edge_index']
        d['lane', 'to', 'agent'].edge_index = data["['lane', 'to', 'agent']"]['edge_index']
        d['lane', 'to', 'lane'].encoder_mask = data["['lane', 'to', 'lane']"]['encoder_mask']
        d['lane', 'to', 'agent'].encoder_mask = data["['lane', 'to', 'agent']"]['encoder_mask']
        d['agent', 'to', 'agent'].encoder_mask = data["['agent', 'to', 'agent']"]['encoder_mask']
        batch_data.append(d)
    return batch_data

'''
