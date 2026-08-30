"""Minimal preprocessing transform required by RTE feature caching."""

import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import BaseTransform

from src.rosettasim.eval.rte.preprocess import TokenProcessor


class WaymoTargetBuilder(BaseTransform):
    def __init__(
        self,
        num_historical_steps: int,
        num_future_steps: int,
        max_num: int,
        training: bool = False,
    ) -> None:
        self.max_num = max_num
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.step_current = num_historical_steps - 1
        self.training = training

    def _score_trained_agents(self, data):
        position = data["agent"]["position"]
        av_index = torch.where(data["agent"]["role"][:, 0])[0].item()
        distance = torch.norm(position - position[av_index], dim=-1)
        data["agent"]["valid_mask"] &= distance < 150

        role_mask = data["agent"]["role"].any(-1)
        extra_mask = (distance[:, self.step_current] < 100) & (
            data["agent"]["valid_mask"][:, self.step_current + 1 :].sum(-1) >= 5
        )
        train_mask = extra_mask | role_mask
        if train_mask.sum() > self.max_num:
            candidates = torch.where(extra_mask & ~role_mask)[0]
            count = self.max_num - int(role_mask.sum())
            selected = candidates[torch.randperm(candidates.size(0))[:count]]
            train_mask = role_mask.clone()
            train_mask[selected] = True
        data["agent"]["train_mask"] = train_mask
        return data

    def __call__(self, data) -> HeteroData:
        if self.training:
            data = self._score_trained_agents(data)
        return HeteroData(TokenProcessor._tokenize_map(data))
