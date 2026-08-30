# Adopted from FastChat and tatsu-lab@stanford_alpaca.
# Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois,
# Xuechen Li. Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import transformers
import argparse
from omegaconf import OmegaConf
from transformers import PrinterCallback, TrainingArguments

from src.rosettasim.data.traffic import make_supervised_data_module
from src.rosettasim.model.builder import apply_traffic_compat_config
from src.rosettasim.model.tokenizer.loader import load_motion_map_tokenizer
from src.rosettasim.train.callbacks import ShowTrainableTreeCallback
from src.rosettasim.train.trainer import TrafficTrainer


local_rank = None
PROJECT_ROOT = pathlib.Path(
    os.environ.get(
        "ROSETTASIM_PROJECT_ROOT",
        pathlib.Path(__file__).resolve().parents[3].as_posix(),
    )
)
CONFIG_DIR = os.environ.get("ROSETTASIM_CONFIG_DIR", str(PROJECT_ROOT / "configs"))


def rank0_print(*args) -> None:
    if local_rank in (0, -1, None):
        print(*args)


@dataclass
class TrafficTrainingArguments(TrainingArguments):
    """Training arguments with the project-specific options."""

    resume_from: Optional[str] = field(
        default=None,
        metadata={"help": "Path to resume training from a checkpoint."},
    )
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={"help": "Attention implementation for the backbone."},
    )
    finetune: bool = field(
        default=False,
        metadata={"help": "Skip initialization of traffic modules when true."},
    )


MODEL_CLASSES = {
    "qwen": ("src.rosettasim.model.language_model.traffic_qwen", "TrafficLLMforCausalLM"),
}


def load_model_class(backbone: str):
    """Load only the selected backbone so unused model stacks stay unloaded."""
    if backbone not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown backbone {backbone!r}; expected one of {sorted(MODEL_CLASSES)}"
        )
    module_name, class_name = MODEL_CLASSES[backbone]
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


def safe_save_model_for_hf_trainer(
    trainer: transformers.Trainer,
    output_dir: str,
) -> None:
    """Save the final model, synchronizing DeepSpeed before gathering weights."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
    trainer.save_model(output_dir)


def load_training_config(
    model_name: str | None = None,
    overrides: list[str] | None = None,
    config_path: str | Path | None = None,
):
    overrides = [
        item[2:] if item.startswith("++") else item
        for item in (overrides or [])
    ]
    train_path = Path(config_path) if config_path else Path(CONFIG_DIR) / "train.yaml"
    if not train_path.is_file():
        raise FileNotFoundError(f"Training config not found: {train_path}")
    train_cfg = OmegaConf.load(train_path)
    model_name = model_name or str(train_cfg.name)
    model_path = Path(CONFIG_DIR) / "models" / f"{model_name}.yaml"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model config not found: {model_path}")
    model_cfg = OmegaConf.load(model_path)
    training_model_cfg = OmegaConf.create(
        {"model": OmegaConf.to_container(model_cfg.model, resolve=False)}
    )
    cfg = OmegaConf.merge(
        train_cfg,
        training_model_cfg,
        OmegaConf.from_dotlist(overrides or []),
    )
    if cfg.model.name != model_name:
        raise ValueError(
            f"Model config name mismatch: selected {model_name!r}, "
            f"config contains {cfg.model.name!r}"
        )
    if model_name == "smart":
        raise ValueError("SMART is evaluation-only; training supports RosettaSim models")
    OmegaConf.resolve(cfg)
    deepspeed_path = Path(cfg.trainer.deepspeed)
    if not deepspeed_path.is_absolute():
        cfg.trainer.deepspeed = str(PROJECT_ROOT / deepspeed_path)
    return cfg


def train(cfg) -> None:
    global local_rank

    backbone = str(cfg.model.backbone)
    if backbone not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown backbone {backbone!r}; expected one of {sorted(MODEL_CLASSES)}"
        )

    model_args = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    data_args = OmegaConf.to_container(cfg.data, resolve=True)
    training_args = TrafficTrainingArguments(
        **OmegaConf.to_container(cfg.trainer, resolve=True)
    )
    if not training_args.finetune and not model_args.get("pretrain_enc"):
        raise ValueError(
            "Training from the Qwen base requires PRETRAIN_MOTION_ENC; "
            "a complete RosettaSim inference checkpoint does not."
        )
    if not training_args.finetune and not model_args.get("model_name_or_path"):
        raise ValueError(
            "Training from the Qwen base requires ROSETTASIM_QWEN_MODEL_PATH."
        )
    local_rank = training_args.local_rank

    train_dir = pathlib.Path(training_args.output_dir).parent
    os.environ.setdefault("WANDB_DIR", str(train_dir / "wandb"))
    os.environ.setdefault("WANDB_ARTIFACT_DIR", str(train_dir / "artifacts"))

    model_class = load_model_class(backbone)
    model = model_class.from_pretrained(
        model_args.model_name_or_path,
        local_files_only=model_args.local_files_only,
        attn_implementation=training_args.attn_implementation,
        dtype=torch.bfloat16 if training_args.bf16 else None,
        ignore_mismatched_sizes=True,
    )

    if training_args.bf16:
        model = model.to(torch.bfloat16)
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, inputs, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = load_motion_map_tokenizer(
        getattr(model_args, "tokenizer_path", None),
        local_files_only=model_args.local_files_only,
        compute_dtype=torch.float32,
    )
    apply_traffic_compat_config(model, tokenizer)

    model_args.vocab_size = tokenizer.vocab_size
    model_args.motion_projector.hidden_dim = model.config.hidden_size
    model.config.add_new_args("motion_projector", dict(model_args.motion_projector))
    model.config.add_new_args("motion_enc", dict(model_args.motion_enc))
    model.config.add_new_args("map_projector", dict(model_args.map_projector))

    model_args.hidden_size = model.config.hidden_size
    if not training_args.finetune:
        model.get_model().initialize_modules(model_args=model_args)

    model.requires_grad_(True)
    model.get_model().motion_enc[0].encoder.agent_encoder.bos_a_emb.requires_grad_(True)

    freeze_modules = set(getattr(model_args, "freeze_modules", []))
    if "llm" in freeze_modules:
        model.get_model().layers.requires_grad_(False)
        for layer in getattr(model_args, "llm_tune_layers", []):
            model.get_model().layers[layer].requires_grad_(True)
    if "enc" in freeze_modules:
        rank0_print("Freezing motion encoder...")
        model.get_model().motion_enc[0].requires_grad_(False)
        model.get_model().motion_enc[0].encoder.agent_encoder.bos_a_emb.requires_grad_(True)
    if "roadnet" in freeze_modules:
        rank0_print("Freezing roadnet...")
        model.get_model().map_projector[0].requires_grad_(False)

    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_args=data_args,
    )
    trainer = TrafficTrainer(
        model=model,
        args=training_args,
        callbacks=[ShowTrainableTreeCallback()],
        **data_module,
    )
    rank0_print(f"Backbone: {backbone}")
    rank0_print(f"Batch size per device: {training_args.per_device_train_batch_size}")
    rank0_print(f"Trainer detected n_gpu = {trainer.args.n_gpu}")
    trainer.remove_callback(PrinterCallback)

    if training_args.resume_from is not None:
        rank0_print(f"Resuming training from checkpoint: {training_args.resume_from}")
        trainer.train(resume_from_checkpoint=training_args.resume_from)
    elif list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        rank0_print(f"Resuming latest checkpoint in {training_args.output_dir}")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer, training_args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a RosettaSim model")
    parser.add_argument("--config", default=str(Path(CONFIG_DIR) / "train.yaml"))
    parser.add_argument("--model", default=None)
    args, overrides = parser.parse_known_args()
    train(load_training_config(args.model, overrides, args.config))
