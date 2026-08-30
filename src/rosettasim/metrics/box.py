import torch
from torch import Tensor



def get_yaw_rotation(yaw):
    """
    Computes a 3D rotation matrix given a yaw angle (rotation around the Z-axis).

    Args:
        yaw: torch.Tensor of any shape, representing yaw angles in radians.

    Returns:
        rotation: torch.Tensor of shape [input_shape, 3, 3], representing the rotation matrices.
    """
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    ones = torch.ones_like(yaw)
    zeros = torch.zeros_like(yaw)

    return torch.stack([
        torch.stack([cos_yaw, -sin_yaw, zeros], dim=-1),
        torch.stack([sin_yaw, cos_yaw, zeros], dim=-1),
        torch.stack([zeros, zeros, ones], dim=-1),
    ], dim=-2)



def get_upright_3d_box_corners(boxes: Tensor):
    """
    Given a set of upright 3D bounding boxes, return its 8 corner points.

    Args:
        boxes: torch.Tensor [N, 7]. The inner dims are [center{x,y,z}, length, width,
               height, heading].

    Returns:
        corners: torch.Tensor [N, 8, 3].
    """
    center_x, center_y, center_z, length, width, height, heading = boxes.unbind(dim=-1)

    # Compute rotation matrix [N, 3, 3]
    rotation = get_yaw_rotation(heading)

    # Translation [N, 3]
    translation = torch.stack([center_x, center_y, center_z], dim=-1)

    l2, w2, h2 = length * 0.5, width * 0.5, height * 0.5

    # Define the 8 corners in local coordinates [N, 8, 3]
    corners_local = torch.stack([
        torch.stack([ l2,  w2, -h2], dim=-1),
        torch.stack([-l2,  w2, -h2], dim=-1),
        torch.stack([-l2, -w2, -h2], dim=-1),
        torch.stack([ l2, -w2, -h2], dim=-1),
        torch.stack([ l2,  w2,  h2], dim=-1),
        torch.stack([-l2,  w2,  h2], dim=-1),
        torch.stack([-l2, -w2,  h2], dim=-1),
        torch.stack([ l2, -w2,  h2], dim=-1),
    ], dim=1)  # Shape: [N, 8, 3]

    # Rotate and translate the corners
    corners = torch.einsum('n i j, n k j -> n k i', rotation, corners_local) + translation.unsqueeze(1)

    return corners
