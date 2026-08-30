from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from src.rosettasim.eval.config import (
    RunLayout,
    expanded_gpu_list,
    load_eval_config,
    rte_judge_devices,
    rte_worker_count,
    trajtok_metric_devices,
    validate_eval_config,
)

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def _worker_command(
    layout: RunLayout,
    rank: int,
    world_size: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.rosettasim.eval.rollout",
        "--config",
        str(layout.config_path),
        "--rank",
        str(rank),
        "--world_size",
        str(world_size),
        "--device",
        "cuda",
        "--dist_dump_dir",
        str(layout.shards_dir),
        "--output_dir",
        str(layout.root),
    ]


def _rte_command(layout: RunLayout, rollout_dir: Path | None = None) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.rosettasim.eval.rte.runner",
        "--config",
        str(layout.config_path),
        "--path",
        str(rollout_dir or layout.rollouts_dir),
        "--output-path",
        str(layout.rte_metrics_path),
    ]


def _fast_wosac_command(layout: RunLayout, cfg: DictConfig) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.rosettasim.eval.short",
        "--shards-dir",
        str(layout.shards_dir),
        "--output-path",
        str(layout.wosac_metrics_path),
        "--version",
        "2024",
        "--device",
        str(cfg.backend.get("device", "cuda:0")),
    ]


def _print_dry_run(cfg: DictConfig, layout: RunLayout, stage: str) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"Run directory: {layout.root}")
    if stage in {"run", "rollout"}:
        gpu_list = expanded_gpu_list(cfg)
        print(f"Rollout workers: {len(gpu_list)} on GPUs {gpu_list}")
        print(
            "Worker command template:",
            " ".join(_worker_command(layout, 0, len(gpu_list))),
        )
    if cfg.task == "long" and stage in {"run", "metric"}:
        print("RTE command:", " ".join(_rte_command(layout)))
        if cfg.backend.name == "trajtok":
            print(
                "TrajTok feature workers: "
                f"{rte_worker_count(cfg)} across {trajtok_metric_devices(cfg)} "
                f"({cfg.backend.workers_per_gpu} per GPU)"
            )
            print(f"Judge servers: {rte_judge_devices(cfg)}")
    elif cfg.task == "short" and stage in {"run", "metric"}:
        print(f"WOSAC metrics output: {layout.wosac_metrics_path}")
        print(f"WOSAC metrics backend: {cfg.backend.name}")
        print("WOSAC command:", " ".join(_fast_wosac_command(layout, cfg)))
    if stage == "submission":
        print(f"WOSAC submission output: {layout.submission_dir}")


def _clear_stage_outputs(layout: RunLayout, stage: str, task: str) -> None:
    layout.marker(stage).unlink(missing_ok=True)
    if stage == "rollout":
        layout.marker("metric").unlink(missing_ok=True)
        layout.marker("submission").unlink(missing_ok=True)
        for path in layout.shards_dir.glob("metrics_shard_*.pkl*"):
            path.unlink()
        if task == "long":
            for path in layout.rollouts_dir.glob("*.pkl"):
                path.unlink()
    elif stage == "metric":
        output = layout.rte_metrics_path if task == "long" else layout.wosac_metrics_path
        output.unlink(missing_ok=True)
    elif stage == "submission" and layout.submission_dir.exists():
        shutil.rmtree(layout.submission_dir)
        layout.submission_dir.mkdir(parents=True)


def _write_marker(layout: RunLayout, stage: str) -> None:
    layout.marker(stage).touch()


def _require_marker(layout: RunLayout, stage: str) -> None:
    marker = layout.marker(stage)
    if not marker.is_file():
        raise RuntimeError(
            f"{stage} stage has not completed for {layout.root}. "
            f"Missing marker: {marker.name}"
        )


def _convert_long_rollouts(cfg: DictConfig, layout: RunLayout) -> int:
    count = 0
    for shard_path in sorted(layout.shards_dir.glob("metrics_shard_*.pkl")):
        with open(shard_path, "rb") as f:
            shard = pickle.load(f)
        for rollout in shard["rollouts"]:
            scenario_id = rollout["_scenario_id"]
            if isinstance(scenario_id, (list, tuple)):
                scenario_id = scenario_id[0]
            scenario_id = str(scenario_id)
            rollout["tfrecord_path"] = [
                str(Path(cfg.data.tf_record_dir) / f"{scenario_id}.tfrecords")
            ]
            output_path = layout.rollouts_dir / f"{scenario_id}.pkl"
            temp_path = output_path.with_suffix(".pkl.tmp")
            with open(temp_path, "wb") as f:
                pickle.dump(rollout, f)
            os.replace(temp_path, output_path)
            count += 1
    if count == 0:
        raise RuntimeError(f"No long-term rollouts found in {layout.shards_dir}")
    return count


def _materialize_external_rollouts(
    cfg: DictConfig,
    source_dir: Path,
    target_dir: Path,
) -> Path:
    """Copy external long rollouts while repairing machine-local TFRecord paths."""
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for source_path in sorted(source_dir.glob("*.pkl")):
        with source_path.open("rb") as file_obj:
            rollout = pickle.load(file_obj)
        scenario_id = rollout.get("_scenario_id", source_path.stem)
        if isinstance(scenario_id, (list, tuple)):
            scenario_id = scenario_id[0]
        scenario_id = str(scenario_id)
        rollout["tfrecord_path"] = [
            str(Path(cfg.data.tf_record_dir) / f"{scenario_id}.tfrecords")
        ]
        target_path = target_dir / f"{scenario_id}.pkl"
        temp_path = target_path.with_suffix(".pkl.tmp")
        with temp_path.open("wb") as file_obj:
            pickle.dump(rollout, file_obj)
        os.replace(temp_path, target_path)
        count += 1
    if count == 0:
        raise RuntimeError(f"No scenario rollouts found in {source_dir}")
    return target_dir


def run_rollout(
    cfg: DictConfig,
    layout: RunLayout,
    force: bool = False,
) -> None:
    marker = layout.marker("rollout")
    if marker.exists() and not force:
        print(f"Skipping completed rollout stage: {layout.root}")
        return
    _clear_stage_outputs(layout, "rollout", cfg.task)

    gpu_list = expanded_gpu_list(cfg)
    world_size = len(gpu_list)
    processes: list[subprocess.Popen] = []
    for rank, gpu in enumerate(gpu_list):
        env = os.environ.copy()
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": gpu,
                "OMP_NUM_THREADS": str(cfg.backend.get("omp_num_threads", 1)),
                "MKL_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "PYTHONHASHSEED": "0",
            }
        )
        print(f"Starting rollout worker {rank}/{world_size} on GPU {gpu}")
        processes.append(
            subprocess.Popen(_worker_command(layout, rank, world_size), env=env)
        )

    return_codes = [process.wait() for process in processes]
    failed = [rank for rank, code in enumerate(return_codes) if code != 0]
    if failed:
        raise RuntimeError(f"Rollout workers failed: {failed}")

    shards = sorted(layout.shards_dir.glob("metrics_shard_*.pkl"))
    if len(shards) != world_size:
        raise RuntimeError(
            f"Expected {world_size} rollout shards, found {len(shards)} "
            f"in {layout.shards_dir}"
        )
    if cfg.task == "long":
        count = _convert_long_rollouts(cfg, layout)
        print(f"Saved {count} scenario rollouts to {layout.rollouts_dir}")
    _write_marker(layout, "rollout")


def _run_fast_wosac_metric(cfg: DictConfig, layout: RunLayout) -> None:
    if not list(layout.shards_dir.glob("metrics_shard_*.pkl")):
        raise RuntimeError(f"No rollout shards found in {layout.shards_dir}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.rollout_gpus[0])
    subprocess.run(_fast_wosac_command(layout, cfg), env=env, check=True)


def _run_long_metric(
    cfg: DictConfig,
    layout: RunLayout,
    rollout_dir: Path | None = None,
) -> None:
    if rollout_dir is not None:
        rollout_dir = _materialize_external_rollouts(
            cfg,
            rollout_dir,
            layout.rollouts_dir / "external",
        )
    else:
        rollout_dir = layout.rollouts_dir
    rollout_files = list(rollout_dir.glob("*.pkl"))
    if not rollout_files:
        raise RuntimeError(f"No scenario rollouts found in {rollout_dir}")
    env = os.environ.copy()
    devices = cfg.backend.get("cuda_visible_devices")
    if not devices:
        devices = cfg.backend.get("gpus", cfg.rollout_gpus)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(device) for device in devices)
    subprocess.run(_rte_command(layout, rollout_dir), env=env, check=True)


def run_metric(
    cfg: DictConfig,
    layout: RunLayout,
    force: bool = False,
    rollout_dir: str | None = None,
) -> None:
    external_rollout_dir = Path(rollout_dir).expanduser() if rollout_dir else None
    if external_rollout_dir is None:
        _require_marker(layout, "rollout")
    elif not external_rollout_dir.is_dir():
        raise FileNotFoundError(f"Rollout directory not found: {external_rollout_dir}")
    marker = layout.marker("metric")
    if marker.exists() and not force:
        print(f"Skipping completed metric stage: {layout.root}")
        return
    _clear_stage_outputs(layout, "metric", cfg.task)
    if cfg.task == "short":
        _run_fast_wosac_metric(cfg, layout)
    else:
        _run_long_metric(cfg, layout, external_rollout_dir)
    _write_marker(layout, "metric")


def run_submission(
    cfg: DictConfig,
    layout: RunLayout,
    force: bool = False,
) -> None:
    if cfg.task != "short":
        raise ValueError("submission is only supported for short evaluation")
    _require_marker(layout, "rollout")
    marker = layout.marker("submission")
    if marker.exists() and not force:
        print(f"Skipping completed submission stage: {layout.root}")
        return
    _clear_stage_outputs(layout, "submission", cfg.task)

    from src.rosettasim.eval.submission import generate_submission

    generate_submission(
        layout.shards_dir,
        layout.submission_dir,
        cfg.name,
    )
    _write_marker(layout, "submission")


def cleanup_shards(cfg: DictConfig, layout: RunLayout) -> None:
    if not cfg.cleanup_shards:
        return
    for path in layout.shards_dir.glob("metrics_shard_*.pkl"):
        path.unlink()
    print(f"Removed intermediate shards from {layout.shards_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified RosettaSim evaluation pipeline")
    subparsers = parser.add_subparsers(dest="stage", required=True)
    for stage in ("run", "rollout", "metric", "submission"):
        stage_parser = subparsers.add_parser(stage)
        stage_parser.add_argument("--task", choices=("short", "long"), required=True)
        stage_parser.add_argument("--model", required=True)
        stage_parser.add_argument(
            "--backend",
            default=None,
            help="Metric backend; not needed for submission",
        )
        stage_parser.add_argument(
            "overrides",
            nargs="*",
            metavar="++KEY=VALUE",
            help="Hydra-style config override, for example ++model.infer.top_k=48",
        )
        stage_parser.add_argument("--force", action="store_true")
        stage_parser.add_argument("--dry-run", action="store_true")
        stage_parser.add_argument(
            "--seed",
            default=None,
            help="Override the seed with an integer or the explicit value 'random'.",
        )
        if stage == "metric":
            stage_parser.add_argument("--rollout-dir")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.stage in {"run", "metric"} and args.backend is None:
            raise ValueError("--backend is required for run and metric stages")
        invalid_overrides = [item for item in args.overrides if not item.startswith("++")]
        if invalid_overrides:
            raise ValueError(
                "Config overrides must use Hydra syntax ++key=value: "
                + ", ".join(invalid_overrides)
            )
        overrides = list(args.overrides)
        if args.seed is not None:
            overrides.append(f"++seed={args.seed}")
        cfg = load_eval_config(
            overrides=overrides,
            task=args.task,
            model=args.model,
            backend=args.backend,
        )
        validate_eval_config(cfg, args.stage)
    except (OSError, ValueError, OmegaConfBaseException) as exc:
        parser.error(str(exc))
    layout = RunLayout.from_config(cfg)

    if args.dry_run:
        _print_dry_run(cfg, layout, args.stage)
        return

    layout.create(cfg)
    if args.stage == "rollout":
        run_rollout(cfg, layout, args.force)
    elif args.stage == "metric":
        run_metric(cfg, layout, args.force, args.rollout_dir)
        cleanup_shards(cfg, layout)
    elif args.stage == "submission":
        run_submission(cfg, layout, args.force)
        cleanup_shards(cfg, layout)
    else:
        run_rollout(cfg, layout, args.force)
        run_metric(cfg, layout, args.force)
        cleanup_shards(cfg, layout)


if __name__ == "__main__":
    main()
