from __future__ import annotations

import argparse
import os
import pickle
import struct
from pathlib import Path
from typing import Any, Iterator

import torch
from google.protobuf import text_format
from tqdm import tqdm
from waymo_open_dataset.protos import scenario_pb2, sim_agents_metrics_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs

from src.rosettasim.eval.utils import print_and_save_table
from src.rosettasim.third_party import require_trajtok

EXPECTED_ROLLOUTS = 32
EXPECTED_STEPS = 80

METRIC_NAMES = [
    "metametric",
    "average_displacement_error",
    "linear_speed_likelihood",
    "linear_acceleration_likelihood",
    "angular_speed_likelihood",
    "angular_acceleration_likelihood",
    "distance_to_nearest_object_likelihood",
    "collision_indication_likelihood",
    "time_to_collision_likelihood",
    "distance_to_road_edge_likelihood",
    "offroad_indication_likelihood",
    "min_average_displacement_error",
    "simulated_collision_rate",
    "simulated_offroad_rate",
]

BUCKET_FIELDS = {
    "kinematic_metrics": [
        "linear_speed",
        "linear_acceleration",
        "angular_speed",
        "angular_acceleration",
    ],
    "interactive_metrics": [
        "distance_to_nearest_object",
        "collision_indication",
        "time_to_collision",
    ],
    "map_based_metrics": [
        "distance_to_road_edge",
        "offroad_indication",
    ],
}


def _load_trajtok() -> tuple[Any, Any]:
    require_trajtok()

    # TrajTok targets a newer Waymo API. The old API used by ar_sim has the
    # same SIM_AGENTS behavior but no ChallengeType argument.
    if not hasattr(submission_specs, "ChallengeType"):
        original_get_sim_agent_ids = submission_specs.get_sim_agent_ids

        class ChallengeType:
            SIM_AGENTS = "sim_agents"

        def get_sim_agent_ids(scenario: Any, challenge_type: Any = None) -> Any:
            del challenge_type
            return original_get_sim_agent_ids(scenario)

        submission_specs.ChallengeType = ChallengeType
        submission_specs.get_sim_agent_ids = get_sim_agent_ids

    from wosac_fast_eval_tool.fast_sim_agents_metrics import metrics
    from wosac_fast_eval_tool.scenario_gt_converter import extract_gt_scenario

    # TrajTok includes the 2025 traffic-light field in these global lists even
    # for 2024. Restrict aggregation to the official 2024 fields.
    metrics._METRIC_FIELD_NAMES_BY_BUCKET["map_based"] = list(
        BUCKET_FIELDS["map_based_metrics"]
    )
    metrics._METRIC_FIELD_NAMES = [
        field
        for fields in metrics._METRIC_FIELD_NAMES_BY_BUCKET.values()
        for field in fields
    ]
    return metrics, extract_gt_scenario


def read_scenario_tfrecord(path: str | Path) -> scenario_pb2.Scenario:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Scenario TFRecord not found: {path}")
    with path.open("rb") as file_obj:
        length_bytes = file_obj.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Invalid TFRecord header: {path}")
        record_length = struct.unpack("<Q", length_bytes)[0]
        if len(file_obj.read(4)) != 4:
            raise ValueError(f"Missing TFRecord length checksum: {path}")
        payload = file_obj.read(record_length)
        if len(payload) != record_length:
            raise ValueError(f"Truncated TFRecord payload: {path}")
        if len(file_obj.read(4)) != 4:
            raise ValueError(f"Missing TFRecord data checksum: {path}")

    scenario = scenario_pb2.Scenario()
    scenario.ParseFromString(payload)
    if not scenario.scenario_id:
        raise ValueError(f"TFRecord contains no scenario ID: {path}")
    return scenario


def rollout_to_prediction(rollout: Any, device: torch.device) -> dict[str, torch.Tensor]:
    scenario_id = rollout.scenario_id
    joint_scenes = list(rollout.joint_scenes)
    if len(joint_scenes) != EXPECTED_ROLLOUTS:
        raise ValueError(
            f"Scenario {scenario_id} has {len(joint_scenes)} rollouts; "
            f"expected {EXPECTED_ROLLOUTS}"
        )

    first_trajectories = list(joint_scenes[0].simulated_trajectories)
    agent_ids = [trajectory.object_id for trajectory in first_trajectories]
    if not agent_ids or len(set(agent_ids)) != len(agent_ids):
        raise ValueError(f"Scenario {scenario_id} has empty or duplicate agent IDs")

    expected_ids = set(agent_ids)
    rollout_states = []
    for rollout_index, joint_scene in enumerate(joint_scenes):
        trajectories = list(joint_scene.simulated_trajectories)
        trajectory_by_id = {trajectory.object_id: trajectory for trajectory in trajectories}
        if len(trajectory_by_id) != len(trajectories):
            raise ValueError(
                f"Scenario {scenario_id} rollout {rollout_index} has duplicate agent IDs"
            )
        if set(trajectory_by_id) != expected_ids:
            raise ValueError(
                f"Scenario {scenario_id} rollout {rollout_index} has inconsistent agent IDs"
            )

        agent_states = []
        for agent_id in agent_ids:
            trajectory = trajectory_by_id[agent_id]
            lengths = {
                len(trajectory.center_x),
                len(trajectory.center_y),
                len(trajectory.center_z),
                len(trajectory.heading),
            }
            if lengths != {EXPECTED_STEPS}:
                raise ValueError(
                    f"Scenario {scenario_id} agent {agent_id} in rollout "
                    f"{rollout_index} does not have {EXPECTED_STEPS} states"
                )
            agent_states.append(
                torch.stack(
                    [
                        torch.tensor(trajectory.center_x),
                        torch.tensor(trajectory.center_y),
                        torch.tensor(trajectory.center_z),
                        torch.tensor(trajectory.heading),
                    ],
                    dim=-1,
                )
            )
        rollout_states.append(torch.stack(agent_states))

    return {
        "agent_id": torch.tensor(agent_ids, dtype=torch.int32, device=device),
        "simulated_states": torch.stack(rollout_states).to(device=device),
    }


def iter_shard_items(shards_dir: str | Path) -> Iterator[tuple[str, Any]]:
    shard_paths = sorted(Path(shards_dir).glob("metrics_shard_*.pkl"))
    if not shard_paths:
        raise RuntimeError(f"No rollout shards found in {shards_dir}")

    for shard_path in shard_paths:
        with shard_path.open("rb") as file_obj:
            shard = pickle.load(file_obj)
        tfrecord_paths = shard.get("tf_name_paths", [])
        rollouts = shard.get("rollouts", [])
        if len(tfrecord_paths) != len(rollouts):
            raise ValueError(
                f"Shard {shard_path} has {len(tfrecord_paths)} TFRecords but "
                f"{len(rollouts)} rollouts"
            )
        yield from zip(tfrecord_paths, rollouts)


def load_2024_config() -> sim_agents_metrics_pb2.SimAgentMetricsConfig:
    trajtok_root = require_trajtok()
    config_path = (
        trajtok_root
        / "wosac_fast_eval_tool/fast_sim_agents_metrics/challenge_2024_config.textproto"
    )
    config = sim_agents_metrics_pb2.SimAgentMetricsConfig()
    with config_path.open() as file_obj:
        text_format.Parse(file_obj.read(), config)
    return config


def aggregate_results(
    scenario_results: list[dict[str, float]],
    config: sim_agents_metrics_pb2.SimAgentMetricsConfig,
) -> dict[str, float]:
    if not scenario_results:
        raise RuntimeError("Fast WOSAC received no scenarios")
    means = {
        name: sum(float(result[name]) for result in scenario_results)
        / len(scenario_results)
        for name in METRIC_NAMES
    }

    buckets = {}
    for bucket_name, fields in BUCKET_FIELDS.items():
        weighted_sum = sum(
            getattr(config, field).metametric_weight
            * means[f"{field}_likelihood"]
            for field in fields
        )
        weight_sum = sum(getattr(config, field).metametric_weight for field in fields)
        buckets[bucket_name] = weighted_sum / weight_sum

    output = {
        "val_closed/wosac/realism_meta_metric": means["metametric"],
        "val_closed/wosac/kinematic_metrics": buckets["kinematic_metrics"],
        "val_closed/wosac/interactive_metrics": buckets["interactive_metrics"],
        "val_closed/wosac/map_based_metrics": buckets["map_based_metrics"],
        "val_closed/wosac/min_ade": means["min_average_displacement_error"],
        "val_closed/wosac/scenario_counter": float(len(scenario_results)),
    }
    output.update(
        {
            f"val_closed/wosac_likelihood/{name}": means[name]
            for name in METRIC_NAMES
        }
    )
    return output


def evaluate(
    shards_dir: str | Path,
    output_path: str | Path,
    device_name: str,
    version: str,
) -> dict[str, float]:
    if version != "2024":
        raise ValueError("Fast WOSAC integration currently only supports version 2024")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device_name}")

    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    metrics, extract_gt_scenario = _load_trajtok()
    config = load_2024_config()
    items = list(iter_shard_items(shards_dir))
    seen_scenarios = set()
    scenario_results = []

    for tfrecord_path, rollout in tqdm(items, desc="Fast WOSAC"):
        scenario = read_scenario_tfrecord(tfrecord_path)
        if scenario.scenario_id != rollout.scenario_id:
            raise ValueError(
                f"Scenario ID mismatch: TFRecord has {scenario.scenario_id}, "
                f"rollout has {rollout.scenario_id}"
            )
        if scenario.scenario_id in seen_scenarios:
            raise ValueError(f"Duplicate scenario in rollout shards: {scenario.scenario_id}")
        seen_scenarios.add(scenario.scenario_id)

        prediction = rollout_to_prediction(rollout, device)
        ground_truth = extract_gt_scenario(scenario, device=device)
        scenario_results.append(
            metrics.compute_scenario_metrics_for_bundle(
                config,
                ground_truth,
                prediction,
                version,
            )
        )

    output = aggregate_results(scenario_results, config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.name}.tmp")
    print_and_save_table(output, save_to_file=True, filename=str(temp_path))
    os.replace(temp_path, output_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="TrajTok fast WOSAC evaluator")
    parser.add_argument("--shards-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--version", choices=["2024"], default="2024")
    args = parser.parse_args()
    evaluate(args.shards_dir, args.output_path, args.device, args.version)


if __name__ == "__main__":
    main()
