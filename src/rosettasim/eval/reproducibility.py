"""Deterministic utilities for RosettaSim evaluation."""

from __future__ import annotations

import random
import secrets

import numpy as np
import torch


def configure_deterministic() -> None:
    """Use deterministic CUDA/math paths for evaluation."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def resolve_seed(value: int | str | None) -> int:
    """Resolve an integer seed or the explicit ``random`` sentinel."""
    if value is None:
        raise ValueError(
            "seed must be set explicitly; use an integer or the explicit value 'random'"
        )
    if isinstance(value, str):
        value = value.strip()
        if value.lower() == "random":
            return secrets.randbelow(2**32)
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid seed {value!r}; expected a non-negative integer or 'random'"
        ) from exc
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return seed


def seed_everything(seed: int) -> None:
    """Seed all RNGs used by the RosettaSim rollout process."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
