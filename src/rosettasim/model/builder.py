import json
from pathlib import Path

import torch

from src.rosettasim.model.tokenizer.loader import load_motion_map_tokenizer

TRAFFIC_BOS_TOKEN_ID = 2049
TRAFFIC_EOS_TOKEN_ID = 2052
TRAFFIC_PAD_TOKEN_ID = 2053


def _infer_model_family(model_path: str) -> str | None:
    """Infer the backbone from a saved checkpoint when its folder is generic."""
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return None

    try:
        with config_path.open() as file:
            config = json.load(file)
    except (OSError, ValueError):
        return None

    model_type = str(config.get("model_type", "")).lower()
    architectures = " ".join(config.get("architectures", [])).lower()
    if "llama" in model_type or "llama" in architectures:
        return "llama"
    if (
        "num_key_value_heads" in config
        or "rope_theta" in config
        or "qwen" in architectures
    ):
        return "qwen"
    if "n_embd" in config or "n_layer" in config or "gpt" in architectures:
        return "gpt"
    return None


def apply_traffic_compat_config(model, tokenizer):
    model.config.bos_token_id = TRAFFIC_BOS_TOKEN_ID
    model.config.eos_token_id = TRAFFIC_EOS_TOKEN_ID
    model.config.pad_token_id = TRAFFIC_PAD_TOKEN_ID
    model.config.tie_word_embeddings = False
    if hasattr(tokenizer, "vocab_size"):
        model.config.add_new_args("traffic_vocab_size", tokenizer.vocab_size)


def load_pretrained_model(model_path, model_base, model_name, device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2'

    model_name_lower = model_name.lower()
    model_family = next(
        (
            family
            for family in ("gpt", "qwen", "llama")
            if family in model_name_lower
        ),
        None,
    )
    model_family = model_family or _infer_model_family(model_path)

    if model_family == "gpt":
        from src.rosettasim.model.language_model.traffic_gpt import TrafficLLMforCausalLM
    elif model_family == "qwen":
        from src.rosettasim.model.language_model.traffic_qwen import TrafficLLMforCausalLM
    elif model_family == "llama":
        from src.rosettasim.model.language_model.traffic_llama import TrafficLLMLlamaForCausalLM as TrafficLLMforCausalLM
    else:
        raise ValueError(
            f"Cannot infer model backbone from model name {model_name!r} or "
            f"checkpoint config at {Path(model_path) / 'config.json'}"
        )

    # Keep model_base as an explicit legacy override, but do not require a
    # separate environment variable for the package's traffic tokenizer.
    tokenizer = load_motion_map_tokenizer(model_base, compute_dtype=torch.float32)
    model = TrafficLLMforCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        **kwargs
    )
    apply_traffic_compat_config(model, tokenizer)
    tokenizer.token_processor.eval()
    return tokenizer, model
