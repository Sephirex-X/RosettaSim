import torch
import torch.nn as nn
import numpy as np

from src.rosettasim.utils import angle_between_2d_vectors, wrap_angle

class Attr_Tokenizer(nn.Module):
    def __init__(self, grid_range, grid_interval, radius, angle_interval):
        super().__init__()
        self.grid_range = grid_range
        self.grid_interval = grid_interval
        self.radius = radius
        self.angle_interval = angle_interval
        self.heading = torch.pi / 2
        
        # Build the spatial grid.
        self._prepare_grid()

        self.grid_size = self.grid.shape[0]  # Number of valid grid points.
        self.angle_size = int(360. / self.angle_interval)

        # The flattened storage order may move the origin, but (0, 0) remains
        # part of the decomposed XY grid.

    @property
    def spatial_vocab_size(self):
        """Vocabulary size of each spatial axis."""
        return self.num_grid

    def _prepare_grid(self):
        # Number of points along each grid axis.
        num_grid = int(self.grid_range / self.grid_interval) + 1 
        self.num_grid = num_grid

        # Build physical coordinates.
        x = torch.linspace(0, num_grid - 1, steps=num_grid)
        y = torch.linspace(0, num_grid - 1, steps=num_grid)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
        
        # Shape: (num_grid**2, 2).
        grid = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)
        
        # Preserve the original Y-axis storage order.
        grid = grid.reshape(num_grid, num_grid, 2).flip(dims=[0]).reshape(-1, 2)
        
        # Center and scale physical coordinates.
        grid = (grid - x.shape[0] // 2) * self.grid_interval

        # Build integer index coordinates in [0, num_grid).
        ix = torch.arange(num_grid)
        iy = torch.arange(num_grid)
        idx_x, idx_y = torch.meshgrid(ix, iy, indexing='xy')
        
        idx_grid = torch.stack([idx_x.flatten(), idx_y.flatten()], dim=-1)
        # Apply the same transform so indices align one-to-one with grid.
        idx_grid = idx_grid.reshape(num_grid, num_grid, 2).flip(dims=[0]).reshape(-1, 2)

        # Mask points outside the configured radius.
        distance = (grid ** 2).sum(-1).sqrt()
        square_mask = ((distance <= self.radius) & (distance >= 0.)) | (distance == 0.)
        
        # Valid physical coordinates.
        self.register_buffer('grid', grid[square_mask])
        
        # Valid integer coordinates [N_valid, 2] as (x_idx, y_idx).
        self.register_buffer('grid_indices', idx_grid[square_mask])
        
        self.register_buffer('dist', torch.norm(self.grid, p=2, dim=-1))
        
        head_vector = torch.stack([torch.tensor(self.heading).cos(), torch.tensor(self.heading).sin()])
        self.register_buffer('dir', angle_between_2d_vectors(ctr_vector=head_vector.unsqueeze(0),
                                            nbr_vector=self.grid))  # (-pi, pi]

        self.square_mask = square_mask.numpy()

    def _apply_rot(self, x, theta):
        # x: (b, l, 2)
        # theta: (b,)
        cos, sin = theta.cos(), theta.sin()
        rot_mat = torch.zeros((theta.shape[0], 2, 2), device=theta.device)
        rot_mat[:, 0, 0] = cos
        rot_mat[:, 0, 1] = sin
        rot_mat[:, 1, 0] = -sin
        rot_mat[:, 1, 1] = cos
        x = torch.bmm(x, rot_mat)
        return x

    def encode_pos(self, x, y, theta_y=None):
        """
        Input: physical coordinates x and y.
        Output: x_token_id, y_token_id, offset_xy
        """
        assert x.dim() == y.dim() and x.shape[-1] == 2 and y.shape[-1] == 2, \
                    f"Invalid input shape x: {x.shape}, y: {y.shape}."
        
        # Compute relative physical positions.
        centered_x = x - y
        if theta_y is not None:
            centered_x = self._apply_rot(centered_x[:, None], -(theta_y - self.heading).expand(x.shape[0]))[:, 0]
        
        # Find the nearest valid point in physical space.
        distance = ((centered_x[:, None] - self.grid.to(x.device)[None, ...]) ** 2).sum(-1).sqrt()
        nearest_idx = torch.argmin(distance, dim=-1)  # Flat valid-grid index.

        # Look up aligned X and Y token IDs.
        xy_indices = self.grid_indices[nearest_idx] # (Batch, 2)
        x_idx = xy_indices[:, 0]
        y_idx = xy_indices[:, 1]

        # Preserve the residual offset from the selected grid point.
        grid_xy = self.grid[nearest_idx]
        offset_xy = centered_x - grid_xy

        # Return independent X and Y tokens.
        return x_idx.long(), y_idx.long(), offset_xy

    def decode_pos(self, x_idx, y_idx, y=None, theta_y=None):
        """
        Input: x_token_id and y_token_id in [0, num_grid).
        Output: physical coordinates.
        """
        # Decode analytically so predictions can extend outside the circular mask.
        center_offset = self.num_grid // 2
        
        phys_x = (x_idx - center_offset) * self.grid_interval
        phys_y = (y_idx - center_offset) * self.grid_interval
        
        centered_x = torch.stack([phys_x, phys_y], dim=-1).float()
        
        # Optionally transform back to world coordinates.
        if y is not None:
            if theta_y is not None:
                centered_x = self._apply_rot(centered_x[:, None], (theta_y - self.heading).expand(centered_x.shape[0]))[:, 0]
            x = centered_x + y
            return x.float()
            
        return centered_x.float()

    def encode_heading(self, heading):
        heading = (wrap_angle(heading) + torch.pi) / (2 * torch.pi) * 360
        index = heading // self.angle_interval
        return index.long()

    def decode_heading(self, index):
        assert torch.all(index >= 0) and torch.all(index < (360 / self.angle_interval))
        angles = index * self.angle_interval - 180
        angles = angles / 360 * (2 * torch.pi)
        return angles.float()
        
    def pad_square(self, prob, indices=None):
        # Restore flattened circular probabilities to the enclosing square grid.
        pad_prob = np.zeros((*prob.shape[:-1], self.square_mask.shape[0]))
        pad_prob[..., self.square_mask] = prob

        square_indices = np.arange(self.square_mask.shape[0])
        circle_indices = np.concatenate([square_indices[self.square_mask], [-1]])
        if indices is not None:
            indices = circle_indices[indices]

        return pad_prob, indices
