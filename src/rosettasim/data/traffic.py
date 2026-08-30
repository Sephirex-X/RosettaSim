from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from src.smart.datamodules.target_builder import (
    WaymoTargetBuilderTrain,
    WaymoTargetBuilderVal,
)
from src.smart.datasets import MultiDataset


class LazySupervisedDataset(Dataset):
    """Lazy Waymo dataset used by both training and validation rollout."""

    def __init__(
        self,
        train_raw_dir: str | None = None,
        train_max_num: int = 32,
        val_raw_dir: str | None = None,
        order: str = "av_first",
        mode: str = "train",
    ) -> None:
        if mode == "train":
            self.transform = WaymoTargetBuilderTrain(train_max_num, order=order)
            self.dataset = MultiDataset(train_raw_dir, self.transform)
        elif mode == "val":
            self.transform = WaymoTargetBuilderVal()
            self.dataset = MultiDataset(val_raw_dir, self.transform)
        else:
            raise ValueError(f"Unsupported dataset mode: {mode}")

    def __len__(self) -> int:
        if hasattr(self.dataset, "__len__"):
            return len(self.dataset)
        return self.dataset.len()

    def __getitem__(self, index: int) -> Dict:
        if hasattr(self.dataset, "__getitem__"):
            return self.dataset[index]
        return self.dataset.get(index)


def _cast_tokenized_values(tokenized: Dict, dtype: torch.dtype) -> Dict:
    for key, value in tokenized.items():
        if isinstance(value, torch.Tensor) and value.dtype in (torch.float32, torch.float64):
            tokenized[key] = value.to(dtype)
    return tokenized


@dataclass
class TrafficDataCollator:
    tokenizer: object
    include_train_mask: bool = False

    def __call__(self, instances: Sequence[Dict]) -> Dict:
        if not instances:
            return {}

        batch = Batch.from_data_list(instances)
        tokenized_map, tokenized_agent = self.tokenizer._tokenize(batch)
        if self.include_train_mask:
            tokenized_agent["train_mask"] = batch["agent"]["train_mask"]

        dtype = self.tokenizer.compute_dtype
        batch["tokenized_map"] = _cast_tokenized_values(tokenized_map, dtype)
        batch["tokenized_agent"] = _cast_tokenized_values(tokenized_agent, dtype)
        return batch


class DataCollatorForSupervisedDataset(TrafficDataCollator):
    def __init__(self, tokenizer, max_agents_limit: int = 300):
        super().__init__(tokenizer=tokenizer, include_train_mask=True)
        self.max_agents_limit = max_agents_limit


class DataCollatorForValDataset(TrafficDataCollator):
    pass


def make_supervised_data_module(tokenizer, data_args) -> Dict:
    train_dataset = LazySupervisedDataset(**data_args)
    return {
        "train_dataset": train_dataset,
        "eval_dataset": None,
        "data_collator": DataCollatorForSupervisedDataset(tokenizer),
    }


def make_val_data_module(tokenizer, data_args) -> Dict:
    val_dataset = LazySupervisedDataset(**data_args)
    return {
        "train_dataset": None,
        "eval_dataset": val_dataset,
        "data_collator": DataCollatorForValDataset(tokenizer),
    }
