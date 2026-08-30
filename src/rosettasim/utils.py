import math

import torch
import shapely
import shapely.affinity
import numpy as np
from rich.console import Console


CONSOLE = Console(width=128)


def angle_between_2d_vectors(
    ctr_vector: torch.Tensor, nbr_vector: torch.Tensor
) -> torch.Tensor:
    return torch.atan2(
        ctr_vector[..., 0] * nbr_vector[..., 1]
        - ctr_vector[..., 1] * nbr_vector[..., 0],
        (ctr_vector[..., :2] * nbr_vector[..., :2]).sum(dim=-1),
    )


def wrap_angle(
    angle: torch.Tensor,
    min_val: float = -math.pi,
    max_val: float = math.pi,
) -> torch.Tensor:
    return min_val + (angle + max_val) % (max_val - min_val)


def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]

def calculate_distances_broadcast(agents_tensor: torch.Tensor, 
                                  anchor_tensor: torch.Tensor) -> torch.Tensor:
    """
    Calculates the minimum physical distance between a batch of agent BBoxes (A, T, 6)
    and a time-varying anchor BBox (1, T, 6).
    
    This function is fully vectorized and uses NumPy broadcasting.
    
    *** REQUIRES SHAPELY 2.0+ ***

    Args:
        agents_tensor (torch.Tensor): 
            Shape (A, T, 6). The 6 dims are [x, y, yaw, L, W, H].
            'yaw' is assumed to be in RADIANS.
            
        anchor_tensor (torch.Tensor): 
            Shape (1, T, 6). The 6 dims are [x, y, yaw, L, W, H].
            'yaw' is assumed to be in RADIANS.

    Returns:
        torch.Tensor: 
            A tensor of shape (A, T) containing the calculated distances.
    """
    
    # --- Version Check ---
    if not hasattr(shapely, 'box'):
        raise ImportError("This function requires Shapely 2.0 or higher for vectorized operations. "
                          "Please upgrade: pip install \"shapely>=2.0\"")

    # --- Shape Validation ---
    A, T, _ = agents_tensor.shape
    A_anchor, T_anchor, _ = anchor_tensor.shape
    
    if T != T_anchor:
        raise ValueError(f"Time dimension mismatch: agents have {T} timesteps, anchor has {T_anchor}.")
    if A_anchor != 1:
        raise ValueError(f"Anchor tensor must have 1 agent (shape [1, T, 6]), but has {A_anchor}.")

    # print(f"Running vectorized (A,T) vs (1,T) broadcast calculation...")
    # --- Helper function to create polygons from a flat (N, 6) array ---
    def _create_vectorized_polygons(flat_np_array):
        # flat_np_array has shape (N, 6)
        x = flat_np_array[:, 0]
        y = flat_np_array[:, 1]
        yaw_rad = flat_np_array[:, 2]
        L = flat_np_array[:, 3]
        W = flat_np_array[:, 4]
        
        half_L = L / 2.0
        half_W = W / 2.0
        polygons = []
        # 1. Create N boxes at origin
        base_polygons = shapely.box(-half_L, -half_W, half_L, half_W)
        for i in range(len(x)):
            # 2. Rotate N boxes
            rotated_polygon = shapely.affinity.rotate(
                base_polygons[i],  yaw_rad[i], origin='center', use_radians=True
            )
            # 3. Translate N boxes
            polygon = shapely.affinity.translate(rotated_polygon, x[i], y[i])
            polygons.append(polygon)
        # Returns a NumPy array of N Polygon objects
        return np.array(polygons)

    # --- Step 1: Create Agent Polygons ---
    # Reshape (A, T, 6) -> (A*T, 6)
    agents_flat_np = agents_tensor.reshape(-1, 6).cpu().numpy()
    # Create N = A*T polygons
    agent_polygons_flat = _create_vectorized_polygons(agents_flat_np)
    # Reshape flat (N,) array of polygons to (A, T)
    agent_polygons_AT = agent_polygons_flat.reshape(A, T)

    # --- Step 2: Create Anchor Polygons ---
    # Reshape (1, T, 6) -> (T, 6)
    anchor_flat_np = anchor_tensor.reshape(-1, 6).cpu().numpy()
    # Create T polygons
    anchor_polygons_flat = _create_vectorized_polygons(anchor_flat_np)
    # Reshape flat (T,) array of polygons to (1, T)
    anchor_polygons_1T = anchor_polygons_flat.reshape(1, T)
    
    # --- Step 3: Calculate Distances (Vectorized Broadcast) ---
    # shapely.distance is a NumPy ufunc.
    # It will broadcast the (1, T) array against the (A, T) array.
    # This computes distance(agent[i,j], anchor[0,j]) for all i,j
    distances_np = shapely.distance(agent_polygons_AT, anchor_polygons_1T)
    
    # --- Step 4: Convert Result Back to Tensor ---
    distances_tensor = torch.from_numpy(distances_np).to(
        dtype=agents_tensor.dtype, device=agents_tensor.device
    )
    
    # print(f"Vectorized broadcast calculation complete in {end_time - start_time:.4f} seconds.")
    
    return distances_tensor

def sorting(pos_, head_, shape_, type='point'):
    """
    The first is ego-car, sorting based on the distance to the ego-car
    Args:
        pos_: [n_agent, n_step, 2]
        head_: [n_agent, n_step]
        shape_: [n_agent, 3]
    Returns:
        sorted_idx: [n_agent, n_step]
    """
    assert type in ['bbox', 'point', 'no']
    pos_ = pos_.to(torch.float32)
    head_ = head_.to(torch.float32)
    shape_ = shape_.to(torch.float32)
    if type == 'bbox':
        agent_context = torch.concatenate([pos_, head_.unsqueeze(-1), shape_.unsqueeze(1).repeat(1, head_.shape[1], 1)], dim=-1)  # [n_agent, n_step, 6]
        ego_context = agent_context[0:1,...]  # [1, n_step, 6]
        distance = calculate_distances_broadcast(agent_context, ego_context)  # [n_agent, n_step]
    elif type == 'point':  
        distance = torch.norm(pos_ - pos_[0:1,...], p=2, dim=-1)  # [n_agent, n_step]
    elif type == 'no':
        distance = torch.arange(pos_.shape[0], device=pos_.device).unsqueeze(-1).repeat(1, pos_.shape[1]).to(torch.float32)  # [n_agent, n_step]
    sorted_scores, sorted_idx = torch.sort(distance, descending=False, dim=0)
    sorted_idx = sorted_idx.long()
    # return sorted_idx
    return sorted_idx
