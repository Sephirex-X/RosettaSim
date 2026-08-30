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

import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import BaseTransform
import numpy as np


class WaymoTargetBuilderTrain(BaseTransform):
    def __init__(self, max_num: int, order: str = "av_first") -> None:
        super(WaymoTargetBuilderTrain, self).__init__()
        self.step_current = 10
        self.max_num = max_num
        self.order = order
        assert order in ["av_first", "random", "standard", "av_first_random"]

    def __call__(self, data) -> HeteroData:
        # InfGen-style caches store a per-timestep shape; the model uses one
        # static size vector per agent.
        if data["agent"]["shape"].dim() == 3:
            data["agent"]["shape"] = data["agent"]["shape"][:, 0]

        pos = data["agent"]["position"]
        av_index = torch.where(data["agent"]["role"][:, 0])[0].item()
        distance = torch.norm(pos - pos[av_index], dim=-1)

        data["agent"]["valid_mask"] = data["agent"]["valid_mask"] & (distance < 150)
        role_train_mask = data["agent"]["role"].any(-1)
        extra_train_mask = (distance[:, self.step_current] < 100) & (
            data["agent"]["valid_mask"][:, self.step_current + 1 :].sum(-1) >= 5
        )
        train_mask = extra_train_mask | role_train_mask

        if train_mask.sum() > self.max_num:
            indices = torch.where(extra_train_mask & ~role_train_mask)[0]
            selected_indices = indices[
                torch.randperm(indices.size(0))[: self.max_num - role_train_mask.sum()]
            ]
            data["agent"]["train_mask"] = role_train_mask
            data["agent"]["train_mask"][selected_indices] = True
        else:
            data["agent"]["train_mask"] = train_mask

        first_valid_timestep = (
            data["agent"]["valid_mask"][:-1, :]
            .cumsum(dim=1)
            .eq(1)
            .float()
            .argmax(dim=-1)
        )
        ordering = torch.argsort(first_valid_timestep, descending=True)
        for key, value in data["agent"].items():
            if not isinstance(value, torch.Tensor):
                continue
            if self.order == "av_first":
                data["agent"][key][:-1] = data["agent"][key][:-1][ordering]
                data["agent"][key] = torch.flip(value, [0])
            elif self.order == "random":
                data["agent"][key] = value[torch.randperm(value.shape[0])]
            elif self.order == "av_first_random":
                data["agent"][key] = torch.flip(value, [0])
                perm = torch.randperm(value.shape[0] - 1)
                data["agent"][key][1:] = data["agent"][key][1:][perm]
        return HeteroData(data)


class WaymoTargetBuilderVal(BaseTransform):
    def __init__(self) -> None:
        super(WaymoTargetBuilderVal, self).__init__()
        self.step_current = 10
        self.max_num = 128

    def __call__(self, data) -> HeteroData:
        # Keep the original InfGen compatibility path used by validation.
        if data["agent"]["shape"].dim() == 3:
            data["agent"]["shape"] = data["agent"]["shape"][:, 0]

        data["agent"]["train_mask"] = np.ones(
            data["agent"]["valid_mask"].shape[0], dtype=bool
        )

        first_valid_timestep = (
            data["agent"]["valid_mask"][:-1, :]
            .cumsum(dim=1)
            .eq(1)
            .float()
            .argmax(dim=-1)
        )
        ordering = torch.argsort(first_valid_timestep, descending=True)
        for key, value in data["agent"].items():
            if isinstance(value, torch.Tensor):
                data["agent"][key][:-1] = data["agent"][key][:-1][ordering]
                data["agent"][key] = torch.flip(value, [0])
        return HeteroData(data)
