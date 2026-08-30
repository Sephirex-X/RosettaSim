"""Latent cache loading and ScenarioDreamer retrieval distances."""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Iterable

import torch
from rich.progress import track

from src.rosettasim.utils import CONSOLE
from src.rosettasim.eval.rte.pickle_compat import load_pickle


def wasserstein_distance_gaussian_matrix(
    mu1: torch.Tensor,
    log_var1: torch.Tensor,
    mu2: torch.Tensor,
    log_var2: torch.Tensor,
) -> torch.Tensor:
    if mu1.shape != log_var1.shape or mu2.shape != log_var2.shape:
        raise ValueError("mu and log_var must have matching shapes")
    if mu1.shape[1] != mu2.shape[1]:
        raise ValueError("Gaussian feature dimensions must match")

    mean_distance = (mu1[:, None] - mu2[None]).square().sum(dim=-1)
    std1 = torch.exp(0.5 * log_var1)
    std2 = torch.exp(0.5 * log_var2)
    std_distance = (std1[:, None] - std2[None]).square().sum(dim=-1)
    return (mean_distance + std_distance).clamp_min(0).sqrt()


def cache_log_features_hash(log_feature_path: str) -> dict:
    root = Path(log_feature_path)
    summary = root / "log_features_cache_summary.pkl"
    if summary.exists():
        with summary.open("rb") as file_obj:
            return load_pickle(file_obj)

    cache = {}
    files = sorted(path for path in root.glob("*.pkl") if path != summary)
    for path in track(files, description="Caching log features"):
        with path.open("rb") as file_obj:
            cache[path.stem] = load_pickle(file_obj)
    with summary.open("wb") as file_obj:
        pickle.dump(cache, file_obj)
    return cache


def _select_latent_files(
    root: Path,
    scenario_ids: Iterable[str] | None,
    num_samples: int | None,
) -> list[Path]:
    files = sorted(
        path for path in root.glob("*.pkl")
        if path.name != "waymo_sd_latents_summary.pkl"
    )
    if scenario_ids is None or num_samples is None:
        return files

    requested = list(scenario_ids)
    if num_samples < len(requested):
        raise ValueError("num_samples must include all requested scenarios")
    by_id = {path.stem: path for path in files}
    selected = files[: num_samples - len(requested)]
    for scenario_id in requested:
        candidate = by_id.get(scenario_id)
        if candidate is None:
            remaining = [path for path in files if path not in selected]
            if not remaining:
                raise RuntimeError("Not enough latent files to replace missing scenarios")
            candidate = random.choice(remaining)
            CONSOLE.print(f"Scenario {scenario_id} has no latent; using {candidate.stem}")
        if candidate not in selected:
            selected.append(candidate)
    return selected


def get_latent_from_cache(
    latent_path: str,
    scen_name_list: list[str] | None = None,
    num_samples: int | None = None,
    devices: str = "cpu",
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    root = Path(latent_path)
    summary = root / "waymo_sd_latents_summary.pkl"
    if summary.exists() and scen_name_list is None and num_samples is None:
        with summary.open("rb") as file_obj:
            cached = load_pickle(file_obj)
    else:
        records = []
        ids = []
        for path in track(
            _select_latent_files(root, scen_name_list, num_samples),
            description="Loading latents",
        ):
            with path.open("rb") as file_obj:
                records.append(load_pickle(file_obj))
            ids.append(path.stem)
        if not records:
            raise RuntimeError(f"No latent files found in {root}")
        cached = {
            "latent_scenario_ids": ids,
            "agent_mu_latent_tensor": torch.cat(
                [record["agent_mu"].mean(0, keepdim=True) for record in records]
            ),
            "lane_mu_latent_tensor": torch.cat(
                [record["lane_mu"].mean(0, keepdim=True) for record in records]
            ),
            "agent_log_var_latent_tensor": torch.cat(
                [record["agent_log_var"].mean(0, keepdim=True) for record in records]
            ),
            "lane_log_var_latent_tensor": torch.cat(
                [record["lane_log_var"].mean(0, keepdim=True) for record in records]
            ),
        }
        if scen_name_list is None and num_samples is None:
            with summary.open("wb") as file_obj:
                pickle.dump(cached, file_obj)

    return (
        cached["latent_scenario_ids"],
        cached["agent_mu_latent_tensor"].to(devices),
        cached["lane_mu_latent_tensor"].to(devices),
        cached["agent_log_var_latent_tensor"].to(devices),
        cached["lane_log_var_latent_tensor"].to(devices),
    )
