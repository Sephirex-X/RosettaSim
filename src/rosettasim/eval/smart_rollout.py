from __future__ import annotations

import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from src.rosettasim.eval.config import distributed_indices
from src.rosettasim.eval.reproducibility import resolve_seed, seed_everything
from src.smart.datasets import MultiDataset
from src.smart.datamodules.target_builder import WaymoTargetBuilderVal
from src.smart.model.smart import SMART
from src.rosettasim.eval.rte.rollout import get_scenario_long_term_rollouts


def _normalize_agent_shape(batch):
    """Convert legacy per-timestep shapes to SMART's static shape format."""
    shape = batch["agent"]["shape"]
    if shape.ndim == 2:
        return
    if shape.ndim != 3 or shape.shape[-1] != 3:
        raise ValueError(
            "SMART expects agent.shape to have shape [num_agents, 3] or "
            f"[num_agents, num_steps, 3], got {tuple(shape.shape)}"
        )

    valid = torch.any(shape != 0, dim=-1)
    if not torch.all(valid.any(dim=1)):
        invalid_agents = (~valid.any(dim=1)).nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"Found agents without a valid shape: {invalid_agents}")

    first_valid = valid.float().argmax(dim=1)
    agent_index = torch.arange(shape.shape[0], device=shape.device)
    batch["agent"]["shape"] = shape[agent_index, first_valid]


def _split_scenarios(batch):
    """Create single-graph batches for the rollout serializer."""
    return [Batch.from_data_list([data]) for data in batch.to_data_list()]


def _load_model(checkpoint_path: str, future_steps: int, device: torch.device) -> SMART:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = OmegaConf.create(checkpoint["hyper_parameters"]["model_config"])
    model_config.decoder.num_future_steps = future_steps
    model = SMART(model_config)
    state_dict = checkpoint.get("state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SMART checkpoint mismatch: missing={list(missing)}, "
            f"unexpected={list(unexpected)}"
        )
    model.to(device)
    model.eval()
    return model


def _scenario_id(batch) -> str:
    value = batch.scenario_id[0] if isinstance(batch.scenario_id, list) else batch.scenario_id
    if isinstance(value, (list, tuple)):
        value = value[0]
    return str(value)


@torch.inference_mode()
def run(args: SimpleNamespace) -> None:
    if args.sim_step != 300 or args.num_rollout != 1:
        raise ValueError("SMART long rollout requires future_steps=300 and num_rollouts=1")

    device = torch.device(args.device)
    if args.batch_size <= 0:
        raise ValueError(f"SMART batch_size must be positive, got {args.batch_size}")
    seed = resolve_seed(args.seed)
    seed_everything(seed)
    model = _load_model(args.model_path, args.sim_step, device)
    dataset = MultiDataset(
        args.val_raw_dir,
        WaymoTargetBuilderVal(),
        tfrecord_dir=args.tf_record_dir,
    )
    indices = distributed_indices(
        len(dataset), args.num_eval_samples, args.rank, args.world_size
    )
    dataset = torch.utils.data.Subset(dataset, indices)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    sampling_scheme = DictConfig(
        {
            "criterium": args.criterium,
            "num_k": args.num_k,
            "temp": args.temperature,
            "top_p": args.topp,
        }
    )

    all_rollouts = []
    all_tf_name_paths = []
    for batch_index, batch in enumerate(dataloader):
        _normalize_agent_shape(batch)
        scenario_batches = _split_scenarios(batch)
        batch = batch.to(device)
        if args.rank == 0:
            print(
                f"[SMART rank 0] Evaluating batch "
                f"{batch_index + 1}/{len(dataloader)} "
                f"({len(scenario_batches)} scenarios)"
            )

        tokenized_map, tokenized_agent = model.token_processor(batch)
        prediction = model.encoder.inference(
            tokenized_map,
            tokenized_agent,
            sampling_scheme,
        )
        agent_batch = tokenized_agent["batch"]
        for scenario_index, scenario_batch in enumerate(scenario_batches):
            scenario_mask = agent_batch == scenario_index
            scenario_batch = scenario_batch.to(device)
            scenario_id = _scenario_id(scenario_batch)
            tfrecord_path = str(Path(args.tf_record_dir) / f"{scenario_id}.tfrecords")
            scenario_batch.tfrecord_path = [tfrecord_path]
            rollout = get_scenario_long_term_rollouts(
                data=scenario_batch,
                smart_pred_traj=prediction["pred_traj_10hz"][scenario_mask].unsqueeze(1),
                smart_pred_z=torch.zeros_like(
                    prediction["pred_z_10hz"][scenario_mask]
                ).unsqueeze(1),
                smart_pred_head=prediction["pred_head_10hz"][scenario_mask].unsqueeze(1),
            )
            all_rollouts.append(rollout)
            all_tf_name_paths.append(tfrecord_path)

    if args.dist_dump_dir:
        os.makedirs(args.dist_dump_dir, exist_ok=True)
        dump_path = Path(args.dist_dump_dir) / f"metrics_shard_{args.rank}.pkl"
        temp_path = dump_path.with_name(f"{dump_path.name}.tmp")
        with temp_path.open("wb") as file_obj:
            pickle.dump(
                {
                    "tf_name_paths": all_tf_name_paths,
                    "rollouts": all_rollouts,
                },
                file_obj,
            )
        os.replace(temp_path, dump_path)
