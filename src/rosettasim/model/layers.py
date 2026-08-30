"""Small model layers owned by RosettaSim."""

from typing import List, Optional

import torch
from torch import nn

from src.smart.utils.weight_init import weight_init


class MLPEmbedding(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.apply(weight_init)

    def forward(
        self,
        continuous_inputs: Optional[torch.Tensor] = None,
        categorical_embs: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if continuous_inputs is None:
            if categorical_embs is None:
                raise ValueError("Both continuous_inputs and categorical_embs are None")
            return torch.stack(categorical_embs).sum(dim=0)
        output = self.mlp(continuous_inputs)
        if categorical_embs is not None:
            output = output + torch.stack(categorical_embs).sum(dim=0)
        return output
