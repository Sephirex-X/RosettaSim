"""Loading helpers for the project-specific motion tokenizer."""

from __future__ import annotations

import os
from typing import Optional

import torch
from transformers import AddedToken

from .MotionMapTokenizer import MotionMapTokenizer


MAP_TOKEN_FILE = "map_traj_token5.pkl"
AGENT_TOKEN_FILE = "agent_vocab_555_s2.pkl"
SPECIAL_TOKENS = {
    2049: "<|mapstart|>",
    2050: "<|mapend|>",
    2051: "<|agentstart|>",
    2052: "<|agentend|>",
    2053: "<|padding|>",
}


def _load_package_tokenizer(*, compute_dtype: torch.dtype):
    """Build the default tokenizer from the tracked token assets."""
    tokenizer = MotionMapTokenizer(
        map_token_file=MAP_TOKEN_FILE,
        agent_token_file=AGENT_TOKEN_FILE,
        map_token_sampling={"num_k": 1, "temp": 1.0},
        agent_token_sampling={"num_k": 1, "temp": 1.0},
        errors="replace",
        unk_token=None,
        bos_token=None,
        eos_token="<|agentend|>",
        pad_token="<|padding|>",
        clean_up_tokenization_spaces=False,
        split_special_tokens=False,
        model_max_length=131072,
        compute_dtype=compute_dtype,
    )

    # The base tokenizer has no text vocabulary; these IDs are part of the
    # traffic model contract.
    decoder = {
        token_id: AddedToken(
            token,
            lstrip=False,
            rstrip=False,
            single_word=False,
            normalized=False,
            special=True,
        )
        for token_id, token in SPECIAL_TOKENS.items()
    }
    tokenizer._added_tokens_decoder = decoder
    tokenizer._added_tokens_encoder = {
        token.content: token_id for token_id, token in decoder.items()
    }
    tokenizer.additional_special_tokens = list(SPECIAL_TOKENS.values())[:4]
    tokenizer.init_kwargs.update(
        {
            "map_token_file": MAP_TOKEN_FILE,
            "agent_token_file": AGENT_TOKEN_FILE,
            "map_token_sampling": {"num_k": 1, "temp": 1.0},
            "agent_token_sampling": {"num_k": 1, "temp": 1.0},
        }
    )
    return tokenizer


def load_motion_map_tokenizer(
    tokenizer_path: Optional[str] = None,
    *,
    local_files_only: bool = True,
    compute_dtype: torch.dtype = torch.float32,
):
    """Load the traffic tokenizer without requiring a tokenizer env var.

    Explicit config values take precedence. The environment variable remains a
    compatibility override for old launch scripts; package-local assets are the
    final fallback.
    """
    source = tokenizer_path or os.environ.get("ROSETTASIM_TOKENIZER_PATH")
    if not source:
        return _load_package_tokenizer(compute_dtype=compute_dtype)
    return MotionMapTokenizer.from_pretrained(
        source,
        local_files_only=local_files_only,
        compute_dtype=compute_dtype,
    )
