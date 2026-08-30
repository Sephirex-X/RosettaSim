from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.rosettasim.eval.reproducibility import resolve_seed


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "configs"
EVAL_CONFIG_ROOT = CONFIG_ROOT / "eval"
MODEL_CONFIG_ROOT = CONFIG_ROOT / "models"

TASK_FIELDS = {
    "task",
    "name",
    "output_dir",
    "seed",
    "future_steps",
    "num_rollouts",
    "insert_agents",
    "num_eval_samples",
    "cleanup_shards",
    "shift",
    "lane_weight",
    "retrieval_k",
    "rollout_gpus",
    "rollout_workers_per_gpu",
    "data",
}
MODEL_FIELDS = {"model"}
BACKEND_FIELDS = {"backend"}
ROOT_FIELDS = TASK_FIELDS | MODEL_FIELDS | BACKEND_FIELDS
TASK_LOCKED_FIELDS = {"future_steps", "num_rollouts", "insert_agents"}


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "RunLayout":
        output_dir = _resolve_path(str(cfg.output_dir))
        return cls(output_dir / str(cfg.name) / f"seed{int(cfg.seed)}")

    @property
    def config_path(self) -> Path:
        return self.root / "resolved_config.yaml"

    @property
    def shards_dir(self) -> Path:
        return self.root / "shards"

    @property
    def rollouts_dir(self) -> Path:
        return self.root / "rollouts"

    @property
    def metrics_dir(self) -> Path:
        return self.root / "metrics"

    @property
    def submission_dir(self) -> Path:
        return self.root / "submission"

    @property
    def wosac_metrics_path(self) -> Path:
        return self.metrics_dir / "wosac_metrics.txt"

    @property
    def rte_metrics_path(self) -> Path:
        return self.metrics_dir / "rte_metrics.xlsx"

    def marker(self, stage: str) -> Path:
        return self.root / f"_{stage.upper()}_SUCCESS"

    def create(self, cfg: DictConfig) -> None:
        for path in (
            self.shards_dir,
            self.rollouts_dir,
            self.metrics_dir,
            self.submission_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, self.config_path)


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_yaml(path: Path) -> DictConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    return OmegaConf.load(path)


def _copy_config(value: Any) -> Any:
    return copy.deepcopy(OmegaConf.to_container(value, resolve=False))


def _model_path(model: str) -> Path:
    return MODEL_CONFIG_ROOT / f"{model}.yaml"


def _task_path(task: str) -> Path:
    return EVAL_CONFIG_ROOT / f"{task}.yaml"


def _backend_path(backend: str) -> Path:
    return EVAL_CONFIG_ROOT / "backend" / f"{backend}.yaml"


def _normalize_overrides(overrides: list[str] | None) -> list[str]:
    """Convert Hydra's ++key=value syntax to OmegaConf dotlist syntax."""
    normalized = []
    for item in overrides or []:
        if item.startswith("++"):
            item = item[2:]
        normalized.append(item)
    return normalized


def _validate_component_shape(cfg: DictConfig) -> None:
    unknown = set(cfg.keys()) - ROOT_FIELDS
    if unknown:
        raise ValueError(
            "Unknown evaluation config fields: " + ", ".join(sorted(unknown))
        )
    if not isinstance(cfg.model, (DictConfig, dict)):
        raise ValueError("model config must be a mapping")
    if not isinstance(cfg.data, (DictConfig, dict)):
        raise ValueError("data config must be a mapping")
    if not isinstance(cfg.backend, (DictConfig, dict)):
        raise ValueError("backend config must be a mapping")


def _effective_inference(model_cfg: DictConfig, task: str) -> DictConfig:
    model = OmegaConf.create(_copy_config(model_cfg))
    infer = OmegaConf.create(_copy_config(model.get("infer", {})))
    task_override = infer.pop(task, {})
    for other_task in ("short", "long"):
        infer.pop(other_task, None)
    return OmegaConf.merge(infer, task_override)


def _compose_components(
    task: str,
    model: str,
    backend: str | None,
    overrides: list[str] | None,
) -> DictConfig:
    overrides = _normalize_overrides(overrides)
    task_cfg = _load_yaml(_task_path(task))
    model_cfg = _load_yaml(_model_path(model))
    backend_cfg = (
        _load_yaml(_backend_path(backend))
        if backend is not None
        else OmegaConf.create({"backend": {"name": "none"}})
    )

    cfg = OmegaConf.merge(task_cfg, model_cfg, backend_cfg)
    cfg.task = task
    cfg.model = OmegaConf.create(_copy_config(cfg.model))
    cfg.model.infer = _effective_inference(cfg.model, task)
    cfg.backend.name = backend or "none"

    override_cfg = OmegaConf.from_dotlist(overrides or [])
    _reject_protocol_overrides(override_cfg)
    _validate_override_paths(cfg, overrides or [])
    cfg = OmegaConf.merge(cfg, override_cfg)
    override_keys = {item.split("=", 1)[0] for item in (overrides or [])}
    if "rollout_workers_per_gpu" not in override_keys:
        model_workers = cfg.model.get("rollout_workers_per_gpu")
        if model_workers is not None:
            cfg.rollout_workers_per_gpu = model_workers
    if cfg.seed is None:
        cfg.seed = cfg.model.infer.get("seed")
    if cfg.seed is not None:
        cfg.seed = resolve_seed(cfg.seed)
    return cfg


def _reject_protocol_overrides(overrides: DictConfig) -> None:
    for field in TASK_LOCKED_FIELDS:
        if field in overrides or f"task.{field}" in overrides:
            raise ValueError(
                f"{field} is owned by the selected task config and cannot be overridden"
            )


def _validate_override_paths(cfg: DictConfig, overrides: list[str]) -> None:
    missing = object()
    for item in overrides:
        key = item.split("=", 1)[0]
        if OmegaConf.select(cfg, key, default=missing) is missing:
            raise ValueError(f"Unknown evaluation config field: {key}")


def load_eval_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    *,
    task: str | None = None,
    model: str | None = None,
    backend: str | None = None,
) -> DictConfig:
    """Load either a resolved worker config or task/model/backend components."""
    if config_path is not None:
        cfg = _load_yaml(Path(config_path).resolve())
        if overrides:
            overrides = _normalize_overrides(overrides)
            _reject_protocol_overrides(OmegaConf.from_dotlist(overrides))
            _validate_override_paths(cfg, overrides)
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    else:
        if not task or not model:
            raise ValueError("task and model are required")
        cfg = _compose_components(task, model, backend, overrides)

    OmegaConf.resolve(cfg)
    if cfg.seed is not None:
        cfg.seed = resolve_seed(cfg.seed)
    _validate_component_shape(cfg)
    OmegaConf.set_struct(cfg, True)
    validate_eval_config(cfg)
    return cfg


def validate_eval_config(cfg: DictConfig, stage: str | None = None) -> None:
    if cfg.task not in {"short", "long"}:
        raise ValueError(f"task must be 'short' or 'long', got {cfg.task!r}")
    if not cfg.name:
        raise ValueError("name must not be empty")
    if int(cfg.future_steps) <= 0:
        raise ValueError("future_steps must be positive")
    if int(cfg.num_rollouts) <= 0:
        raise ValueError("num_rollouts must be positive")
    if cfg.task == "short" and (
        int(cfg.future_steps) != 80 or int(cfg.num_rollouts) != 32
    ):
        raise ValueError("short protocol requires future_steps=80 and num_rollouts=32")
    if cfg.task == "long" and (
        int(cfg.future_steps) != 300 or int(cfg.num_rollouts) != 1
    ):
        raise ValueError("long protocol requires future_steps=300 and num_rollouts=1")
    if bool(cfg.insert_agents) != (cfg.task == "long"):
        raise ValueError("insert_agents must match the selected task protocol")
    if int(cfg.num_eval_samples) == 0 or int(cfg.num_eval_samples) < -1:
        raise ValueError("num_eval_samples must be -1 or a positive integer")
    if cfg.backend.name not in {"trajtok", "waymax", "none"}:
        raise ValueError(f"Unknown evaluation backend: {cfg.backend.name!r}")
    if cfg.backend.name == "none" and stage not in {None, "rollout", "submission"}:
        raise ValueError("--backend is required for run and metric stages")
    if cfg.task == "short" and cfg.backend.name == "waymax":
        raise ValueError("waymax backend is only supported for long evaluation")
    if cfg.model.name == "smart" and cfg.task != "long":
        raise ValueError("SMART is currently supported only for long evaluation")
    # Protect callers that construct a config object without using the loader.
    cfg.seed = resolve_seed(cfg.seed)
    if int(cfg.shift) <= 0 or int(cfg.retrieval_k) <= 0:
        raise ValueError("shift and retrieval_k must be positive")

    for section in (cfg.model, cfg.data, cfg.backend):
        if isinstance(section, DictConfig):
            OmegaConf.set_struct(section, False)

    if stage in {"run", "rollout"}:
        if not cfg.model.get("checkpoint"):
            raise ValueError("model.checkpoint must not be empty")
        if not cfg.data.get("val_raw_dir"):
            raise ValueError("data.val_raw_dir must not be empty")
    if stage in {"run", "metric"}:
        if cfg.task == "long":
            required = ("sd_latents", "log_features_dir", "validation_data_dir", "sd_ckpt_path")
            if cfg.backend.name == "waymax":
                required += ("waymo_validation_tfrecords",)
            missing = [name for name in required if not cfg.backend.get(name)]
            if missing:
                raise ValueError("Missing long evaluation fields: " + ", ".join(missing))


def _backend_devices(cfg: DictConfig, key: str, fallback: str = "cuda:0") -> list[str]:
    devices = cfg.backend.get(key, [])
    if devices:
        return [str(device) for device in devices]
    return [str(cfg.backend.get("device", fallback))]


def trajtok_metric_devices(cfg: DictConfig) -> list[str]:
    return _backend_devices(cfg, "metric_devices")


def rte_judge_devices(cfg: DictConfig) -> list[str]:
    return _backend_devices(cfg, "judge_devices")


def rte_worker_count(cfg: DictConfig) -> int:
    if cfg.backend.name == "trajtok":
        return len(trajtok_metric_devices(cfg)) * int(
            cfg.backend.get("workers_per_gpu", 1)
        )
    return int(cfg.backend.get("num_workers", 1))


def expanded_gpu_list(cfg: DictConfig) -> list[str]:
    gpus = [str(gpu) for gpu in cfg.get("rollout_gpus", [])]
    if not gpus:
        gpus = [str(gpu) for gpu in cfg.backend.get("gpus", [])]
    if not gpus:
        raise ValueError("backend.gpus must contain at least one GPU")
    workers_per_gpu = int(cfg.get("rollout_workers_per_gpu", 1))
    if workers_per_gpu <= 0:
        raise ValueError("backend.rollout_workers_per_gpu must be positive")
    return [gpu for gpu in gpus for _ in range(workers_per_gpu)]


def distributed_indices(
    total_samples: int,
    sample_limit: int,
    rank: int,
    world_size: int,
) -> list[int]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    sample_count = total_samples if sample_limit == -1 else min(total_samples, sample_limit)
    return list(range(sample_count))[rank::world_size]
