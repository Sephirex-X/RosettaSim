def process_value(value):
    """
    Format dictionary values, including scalar tensors, to four decimals.
    """
    # Avoid a hard Torch dependency by checking the scalar protocol.
    if hasattr(value, 'item'):
        try:
            val = value.item()
        except:
            val = value
    elif isinstance(value, str) and "tensor(" in value:
        # Handle serialized values such as "tensor(0.56)".
        import re
        match = re.search(r"tensor\((.*?)\)", value)
        if match:
            try:
                val = float(match.group(1))
            except:
                val = value
        else:
            val = value
    else:
        val = value

    # Format numeric values.
    if isinstance(val, (int, float)):
        return f"{val:.4f}"
    return str(val)

def print_and_save_table(data, save_to_file=False, filename="training_log.txt"):
    """
    Format a dictionary as a table and optionally save it as text.
    """
    if not data:
        print("No metrics to display")
        return

    # Compute column widths.
    keys = list(data.keys())
    processed_values = [process_value(v) for v in data.values()]
    
    # Include padding in both columns.
    max_key_len = max(len(k) for k in keys) + 2
    max_val_len = max(len(v) for v in processed_values) + 2
    
    # Build the table.
    lines = []
    
    # Header.
    header = f"{'Metric Name'.ljust(max_key_len)} | {'Value'.ljust(max_val_len)}"
    separator = "-" * len(header)
    
    lines.append(separator)
    lines.append(header)
    lines.append(separator)
    
    # Data rows.
    for k, v in zip(keys, processed_values):
        line = f"{k.ljust(max_key_len)} | {v.ljust(max_val_len)}"
        lines.append(line)
        
    lines.append(separator)
    
    # Render the table.
    table_str = "\n".join(lines)
    
    # Print to the console.
    print(table_str)
    
    # Optionally save to disk.
    if save_to_file:
        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(table_str)
            print(f"\nSaved metrics to: {filename}")
        except Exception as e:
            print(f"\nFailed to save metrics: {e}")


import torch
from torch import Tensor
def boxes_to_corners(boxes):
    """
    Convert [N, 5] boxes into [N, 4, 2] corner coordinates.
    boxes: [x, y, w, l, yaw]
    """
    x, y, w, l, yaw = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]

    # Local corners: front-right, front-left, rear-left, rear-right.
    dx = torch.tensor([1, 1, -1, -1], device=boxes.device, dtype=boxes.dtype) * (l / 2).unsqueeze(-1)
    dy = torch.tensor([1, -1, -1, 1], device=boxes.device, dtype=boxes.dtype) * (w / 2).unsqueeze(-1)

    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)

    # Rotate local corners: [N, 4].
    # x' = x*cos - y*sin
    # y' = x*sin + y*cos
    rx = dx * cos_yaw.unsqueeze(-1) - dy * sin_yaw.unsqueeze(-1)
    ry = dx * sin_yaw.unsqueeze(-1) + dy * cos_yaw.unsqueeze(-1)

    # Translate to box centers.
    corners = torch.stack([rx + x.unsqueeze(-1), ry + y.unsqueeze(-1)], dim=-1)
    return corners # [N, 4, 2]

def get_axes(corners):
    """
    Build projection axes from rectangle edges.
    corners: [N, 4, 2]
    Returns [N, 2, 2]; two adjacent edges define a rectangle's axes.
    """
    # First edge.
    edge1 = corners[:, 1] - corners[:, 0]
    # Second edge.
    edge2 = corners[:, 2] - corners[:, 1]
    
    # Perpendicular axes.
    axis1 = torch.stack([-edge1[:, 1], edge1[:, 0]], dim=-1)
    axis2 = torch.stack([-edge2[:, 1], edge2[:, 0]], dim=-1)
    
    # Normalize axes.
    axis1 = axis1 / (torch.norm(axis1, dim=-1, keepdim=True) + 1e-8)
    axis2 = axis2 / (torch.norm(axis2, dim=-1, keepdim=True) + 1e-8)
    
    return torch.stack([axis1, axis2], dim=1) # [N, 2, 2]


# Assuming these constants and utils are imported from your existing codebase
# from your_project import box_utils, geometry_utils
# CORNER_ROUNDING_FACTOR = ...
# EXTREMELY_LARGE_DISTANCE = ...
from src.rosettasim.metrics import box as box_utils
from src.rosettasim.metrics import geometry as geometry_utils
from src.rosettasim.metrics.interaction import (
    CORNER_ROUNDING_FACTOR,
)

def compute_distance_query_to_objects(
    query_box: Tensor,  # Shape: [1, 5] -> (x, y, w, l, yaw)
    scene_boxes: Tensor,  # Shape: [N, 5] -> (x, y, w, l, yaw)
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
    safety_distance: float = 3.0
) -> Tensor:
    """
    Computes the minimum distance from a single 'query object' to a set of 'scene objects'.
    Assumes inputs are already masked and valid. Use a single time step/snapshot.
    
    Args:
        query_box: Tensor of shape [1, 5] containing (center_x, center_y, width, length, heading).
        scene_boxes: Tensor of shape [N, 5] containing (center_x, center_y, width, length, heading).
        corner_rounding_factor: Factor for corner rounding logic.
        
    Returns:
        Tensor of shape [1] containing the min distance from the query object to the nearest scene object.
    """
    
    # -----------------------------------------------------------
    # 1. Unpack and Prepare Query Object
    # -----------------------------------------------------------
    q_x, q_y, q_w, q_l, q_yaw = query_box.unbind(-1)
    
    # Calculate shrinking for Query
    query_shrinking = (torch.minimum(q_w, q_l) * corner_rounding_factor / 2.)
    
    # Create shrunk dimensions
    q_l_shrunk = q_l - 2.0 * query_shrinking
    q_w_shrunk = q_w - 2.0 * query_shrinking
    
    # Construct 7-dim box for utils: [x, y, z=0, l, w, h=1, yaw]
    query_box_shrunk_3d = torch.stack([
        q_x, q_y, torch.zeros_like(q_x), 
        q_l_shrunk, q_w_shrunk, torch.ones_like(q_x), q_yaw
    ], dim=-1)

    # Get corners: [1, 4, 2]
    query_corners = box_utils.get_upright_3d_box_corners(query_box_shrunk_3d)[:, :4, :2]

    # -----------------------------------------------------------
    # 2. Unpack and Prepare Scene Objects
    # -----------------------------------------------------------
    s_x, s_y, s_w, s_l, s_yaw = scene_boxes.unbind(-1)
    num_objects = scene_boxes.shape[0]

    # Calculate shrinking for Scene
    scene_shrinking = (torch.minimum(s_w, s_l) * corner_rounding_factor / 2.)

    # Create shrunk dimensions
    s_l_shrunk = s_l - 2.0 * scene_shrinking
    s_w_shrunk = s_w - 2.0 * scene_shrinking

    # Construct 7-dim box for utils
    scene_boxes_shrunk_3d = torch.stack([
        s_x, s_y, torch.zeros_like(s_x),
        s_l_shrunk, s_w_shrunk, torch.ones_like(s_x), s_yaw
    ], dim=-1)
    
    # Get corners: [N, 4, 2]
    scene_corners = box_utils.get_upright_3d_box_corners(scene_boxes_shrunk_3d)[:, :4, :2]

    # -----------------------------------------------------------
    # 3. Minkowski Sum
    # -----------------------------------------------------------
    # Query: [1, 4, 2] -> [N, 4, 2]
    query_corners_expanded = query_corners.expand(num_objects, -1, -1)
    neg_scene_corners = -1.0 * scene_corners
    
    # minkowski_sum shape: [N, num_verts, 2] (Usually num_verts=8 for two rectangles)
    minkowski_sum = geometry_utils.minkowski_sum_of_box_and_box_points(
        box1_points=query_corners_expanded, 
        box2_points=neg_scene_corners,
    )

    # -----------------------------------------------------------
    # 4. Distance Calculation & Overlap Check
    # -----------------------------------------------------------
    
    # Calculate raw distance to polygon boundary
    # Note: If geometry_utils returns positive distance for points inside, we must correct it.
    signed_distances = (
        geometry_utils.signed_distance_from_point_to_convex_polygon(
            query_points=torch.zeros_like(minkowski_sum[:, 0, :]),
            polygon_points=minkowski_sum,
        )
    )

    # --- ADDED: Explicit Overlap Check (Origin inside Minkowski Sum) ---
    # We check if origin (0,0) is inside the convex polygon using cross products.
    # Logic: For a convex polygon wrapping (0,0), cross products of all edges (v[i], v[i+1]) 
    # relative to origin should have the same sign.
    # Since origin is (0,0), Cross(Origin->v[i], Origin->v[i+1]) simplifies to v[i] x v[i+1].
    
    v = minkowski_sum
    v_next = torch.roll(v, shifts=-1, dims=1)
    
    # 2D Cross Product: x1*y2 - x2*y1
    cross_products = v[..., 0] * v_next[..., 1] - v[..., 1] * v_next[..., 0]
    
    # Check if all edges have consistent winding (all positive OR all negative)
    # Using a small epsilon for robustness is good practice, but here strict comparison usually works 
    # if the polygon is well-formed.
    is_inside = (cross_products >= 0).all(dim=1) | (cross_products <= 0).all(dim=1)

    # If inside, the distance should be negative. 
    # If the utility returned a positive 'distance to boundary', we negate it.
    signed_distances = torch.where(
        is_inside, 
        -1.0 * torch.abs(signed_distances), # Ensure it's negative
        signed_distances
    )

    # -----------------------------------------------------------
    # 5. Post-processing (Rounding Correction)
    # -----------------------------------------------------------
    signed_distances -= query_shrinking
    signed_distances -= scene_shrinking

    # -----------------------------------------------------------
    # 6. Reduction
    # -----------------------------------------------------------
    if num_objects == 0:
        return torch.tensor([float('inf')], device=query_box.device)
    # torch.min returns (values, indices), we take values.
    # We want shape [1] to match original "one distance per query step" logic (even if step is 1)
    distance_to_objects = torch.min(signed_distances, dim=0).values.reshape(1)
    is_collision = (distance_to_objects < safety_distance).bool()
    
    return is_collision

def check_collision_with_ttc(
    query_box: torch.Tensor,
    scene_boxes: torch.Tensor,
    query_vel: torch.Tensor = None,
    scene_vels: torch.Tensor = None,
    dt: float = 0.5,
    future_steps: int = 5,
    safety_distance: float = 3.0
) -> torch.Tensor:
    """
    Checks for collision (or safety violation) at current step and future steps using simple projection.
    
    Args:
        query_box: [1, 5] (x, y, w, l, yaw)
        scene_boxes: [N, 5] (x, y, w, l, yaw)
        query_vel: [1, 2] (vx, vy) or None (assumed 0)
        scene_vels: [N, 2] (vx, vy) or None (assumed 0)
        dt: float, time step in seconds
        future_steps: int, number of future steps to check
        safety_distance: float, if provided, used instead of hardcoded 3.0 (though underlying func uses 3.0)
    
    Returns:
        is_collision: [1] Bool Tensor
    """
    
    # 1. Check current overlap
    is_collided_current = compute_distance_query_to_objects(query_box, scene_boxes, safety_distance=safety_distance)
    if is_collided_current.any():
        return is_collided_current

    if scene_vels is None:
        return torch.tensor([False], device=query_box.device)

    scene_v = scene_vels
    # Assume query velocity is 0 if not provided
    if query_vel is not None:
        query_v = query_vel
    else:
        # If no velocity is provided, we can assume the inserted vehicle
        # adopts a cautious velocity, e.g. 0.
        query_v = torch.zeros_like(scene_vels[0:1])

    # 2. Check Future Steps
    for i in range(1, future_steps + 1):
        future_scene_boxes = scene_boxes.clone()
        future_scene_boxes[:, 0:2] += scene_v * (dt * i)
        
        future_query_box = query_box.clone()
        future_query_box[:, 0:2] += query_v * (dt * i)
        
        # compute_distance_query_to_objects uses a hardcoded < 3.0 check.
        # This acts as keeping a 3.0m buffer at all times.
        is_collided = compute_distance_query_to_objects(future_query_box, future_scene_boxes)
        if is_collided.any():
            return is_collided
            
    return torch.tensor([False], device=query_box.device)

def is_overlapping_torch(boxes1, boxes2):
    """
    Compute pairwise overlap between boxes1 and boxes2.
    boxes1: [N, 5] (x, y, w, l, yaw)
    boxes2: [M, 5] (x, y, w, l, yaw)
    return: [N, M] bool tensor
    """
    n = boxes1.shape[0]
    m = boxes2.shape[0]
    device = boxes1.device

    # Convert boxes to corners: [N, 4, 2] and [M, 4, 2].
    corners1 = boxes_to_corners(boxes1)
    corners2 = boxes_to_corners(boxes2)

    # Each rectangle contributes two candidate separating axes.
    axes1 = get_axes(corners1) # [N, 2, 2]
    axes2 = get_axes(corners2) # [M, 2, 2]

    # Iterate over candidate axes; BEV boxes only contribute a small set.
    
    # Start with all pairs overlapping and eliminate separated pairs.
    overlap_mask = torch.ones((n, m), device=device, dtype=torch.bool)

    # Check axes from boxes1.
    for i in range(2):
        axis = axes1[:, i, :] # [N, 2]
        # Project boxes1 onto their own axes: [N, 4].
        proj1 = torch.matmul(corners1, axis.unsqueeze(-1)).squeeze(-1) # [N, 4]
        min1, max1 = proj1.min(dim=1)[0], proj1.max(dim=1)[0] # [N]

        # Project boxes2 onto boxes1 axes: [N, M, 4].
        # axis_expanded: [N, 1, 2], corners2_expanded: [1, M, 4, 2]
        proj2 = torch.matmul(corners2.unsqueeze(0), axis.view(n, 1, 2, 1)).squeeze(-1) # [N, M, 4]
        min2, max2 = proj2.min(dim=2)[0], proj2.max(dim=2)[0] # [N, M]

        # Separate when either projected interval lies strictly before the other.
        separated = (max1.unsqueeze(1) < min2) | (max2 < min1.unsqueeze(1))
        overlap_mask &= (~separated)

    # Check axes from boxes2.
    for i in range(2):
        axis = axes2[:, i, :] # [M, 2]
        # Project boxes2 onto their own axes.
        proj2 = torch.matmul(corners2, axis.unsqueeze(-1)).squeeze(-1) # [M, 4]
        min2, max2 = proj2.min(dim=1)[0], proj2.max(dim=1)[0] # [M]

        # Project boxes1 onto boxes2 axes: [M, N, 4].
        proj1 = torch.matmul(corners1.unsqueeze(0), axis.view(m, 1, 2, 1)).squeeze(-1) # [M, N, 4]
        min1, max1 = proj1.min(dim=2)[0], proj1.max(dim=2)[0] # [M, N]

        separated = (max2.unsqueeze(1) < min1) | (max1 < min2.unsqueeze(1))
        overlap_mask &= (~separated.t())  # Transpose back to [N, M].

    return overlap_mask


# ==========================================
# Example metric data.
# ==========================================

# Tensor-like object used by the standalone example.
class MockTensor:
    def __init__(self, val): self.val = val
    def item(self): return self.val
    def __repr__(self): return f"tensor({self.val})"

my_log_dict = {
    'val_closed/wosac/interactive_metrics': 0.80023545,
    'val_closed/wosac/kinematic_metrics': 0.34761455,
    'val_closed/wosac/min_ade': 4.357954,
    'val_closed/wosac/scenario_counter': MockTensor(11.),
    'val_closed/wosac_likelihood/angular_acceleration_likelihood': MockTensor(0.5601),
    'val_closed/wosac_likelihood/collision_indication_likelihood': MockTensor(0.9990),
    'val_closed/wosac_likelihood/distance_to_nearest_object_likelihood': MockTensor(0.2783),
    'val_closed/wosac_likelihood/simulated_collision_rate': MockTensor(0.),
}

# Standalone smoke example.
if __name__ == "__main__":
    # print("Processing metrics...\n")
    # print_and_save_table(my_log_dict, "metrics_log.txt")

    # Test boxes: [x, y, w, l, yaw].
    b1 = torch.tensor([
        [0.0, 0.0, 2.0, 4.0, 0.0],
        [10.0, 10.0, 2.0, 4.0, 0.0]
    ])
    
    b2 = torch.tensor([
        [1.0, 0.0, 2.0, 4.0, 0.0],  # Overlaps b1[0].
        [5.0, 0.0, 2.0, 4.0, 0.78],  # No overlap.
        [11.0, 10.0, 2.0, 4.0, 0.0],  # Overlaps b1[1].
    ])

    results = is_overlapping_torch(b1, b2)
    print("Overlap matrix [N x M]:")
    print(results)
    # Expected result:
    # row 0: [True, False, False]
    # row 1: [False, False, True]
