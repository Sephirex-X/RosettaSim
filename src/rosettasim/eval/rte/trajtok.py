from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import torch
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs

from src.rosettasim.eval.rte.preprocess import AGENT_STATE
from src.rosettasim.metrics import placement as placement_features
from src.rosettasim.eval.rte.features import (
    MetricFeatures,
    ObjectTrajectories,
    configure_metric_shift,
)
from src.rosettasim.third_party import require_trajtok

TOKEN_SHIFT = 5


def _load_trajtok_features():
    require_trajtok()

    from wosac_fast_eval_tool.fast_sim_agents_metrics import (
        interaction_features,
        map_metric_features,
        trajectory_features,
    )

    return trajectory_features, interaction_features, map_metric_features


def read_scenario_tfrecord(
    path: str | Path,
    expected_scenario_id: Optional[str] = None,
) -> scenario_pb2.Scenario:
    """Reads the first uncompressed record without importing TensorFlow."""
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
    if (
        expected_scenario_id is not None
        and scenario.scenario_id != expected_scenario_id
    ):
        raise ValueError(
            "Scenario ID mismatch: expected "
            f"{expected_scenario_id}, TFRecord contains {scenario.scenario_id}"
        )
    return scenario


def _road_edges(
    scenario: scenario_pb2.Scenario,
    device: torch.device,
) -> list[torch.Tensor]:
    road_edges = []
    for map_feature in scenario.map_features:
        if not map_feature.HasField("road_edge"):
            continue
        points = [
            [point.x, point.y, point.z]
            for point in map_feature.road_edge.polyline
        ]
        if len(points) >= 2:
            road_edges.append(torch.tensor(points, device=device))
    if not road_edges:
        raise ValueError(
            f"Scenario {scenario.scenario_id} contains no usable road edges"
        )
    return road_edges


def _placement_features(
    trajectories: ObjectTrajectories,
    num_agents: int,
    num_future_steps: int,
    evaluate_agent_ids: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        trajectories.av_id == trajectories.processed_av_id == -1
        or evaluate_agent_ids is not None
    ):
        return (
            torch.zeros(num_future_steps // TOKEN_SHIFT),
            torch.zeros(num_future_steps // TOKEN_SHIFT),
            torch.zeros((num_agents, num_future_steps // TOKEN_SHIFT)),
            torch.zeros((num_agents, num_future_steps // TOKEN_SHIFT)),
        )

    if trajectories.av_id != trajectories.processed_av_id:
        raise ValueError(
            "AV IDs disagree: "
            f"{trajectories.av_id} != {trajectories.processed_av_id}"
        )
    required = {
        "state": trajectories.state,
        "token_valid": trajectories.token_valid,
        "token_pos": trajectories.token_pos,
        "processed_object_id": trajectories.processed_object_id,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "Dynamic-agent rollout is missing placement fields: "
            + ", ".join(missing)
        )

    num_placement, num_removement = placement_features.compute_num_placement(
        state=trajectories.state,
        valid=trajectories.token_valid,
        av_id=trajectories.processed_av_id,
        object_id=trajectories.processed_object_id,
        agent_state=AGENT_STATE,
    )
    distance_placement, distance_removement = (
        placement_features.compute_distance_placement(
            position=trajectories.token_pos,
            state=trajectories.state,
            valid=trajectories.valid,
            av_id=trajectories.processed_av_id,
            object_id=trajectories.processed_object_id,
            agent_state=AGENT_STATE,
        )
    )
    token_start = (
        submission_specs.CURRENT_TIME_INDEX + 1
    ) // TOKEN_SHIFT
    return (
        num_placement[token_start:],
        num_removement[token_start:],
        distance_placement[:, token_start:],
        distance_removement[:, token_start:],
    )


def compute_metric_features_trajtok(
    simulate_trajectories: ObjectTrajectories,
    scenario_log: scenario_pb2.Scenario,
    evaluate_agent_ids: Optional[torch.Tensor] = None,
    device: str | torch.device = "cuda",
    shift: int = 5,
    agent_chunk_size: int = 16,
) -> MetricFeatures:
    """Computes long-horizon features with bounded pairwise GPU memory."""
    configure_metric_shift(shift)
    if agent_chunk_size <= 0:
        raise ValueError("agent_chunk_size must be positive")
    device = torch.device(device)
    trajectory_features, interaction_features, map_metric_features = (
        _load_trajtok_features()
    )

    if evaluate_agent_ids is None:
        evaluated_mask = torch.ones(
            simulate_trajectories.object_id.shape[0], dtype=torch.bool
        )
    else:
        evaluated_mask = torch.isin(
            simulate_trajectories.object_id, evaluate_agent_ids
        )
    evaluated_mask_device = evaluated_mask.to(device)
    future_start = submission_specs.CURRENT_TIME_INDEX + 1

    x = simulate_trajectories.x.to(device)
    y = simulate_trajectories.y.to(device)
    z = simulate_trajectories.z.to(device)
    heading = simulate_trajectories.heading.to(device)
    length = simulate_trajectories.length.to(device)
    width = simulate_trajectories.width.to(device)
    height = simulate_trajectories.height.to(device)
    valid = simulate_trajectories.valid.bool().to(device)

    full_trajectories = torch.stack((x, y, z, heading), dim=-1).unsqueeze(0)
    linear_speed, linear_accel, angular_speed, angular_accel = (
        trajectory_features.compute_kinematic_features(
            full_trajectories,
            seconds_per_step=submission_specs.STEP_DURATION_SECONDS,
        )
    )
    linear_speed = linear_speed[0, evaluated_mask_device, future_start:]
    linear_accel = linear_accel[0, evaluated_mask_device, future_start:]
    angular_speed = angular_speed[0, evaluated_mask_device, future_start:]
    angular_accel = angular_accel[0, evaluated_mask_device, future_start:]

    boxes = torch.stack(
        (x, y, z, length, width, height, heading), dim=-1
    ).unsqueeze(0)
    future_boxes = boxes[:, :, future_start:]
    future_valid = valid[:, future_start:]
    road_edges = _road_edges(scenario_log, device)
    evaluated_indices = torch.where(evaluated_mask_device)[0]
    if evaluated_indices.numel() == 0:
        raise ValueError("No evaluated agents are present in the rollout")

    distance_chunks = []
    ttc_chunks = []
    road_edge_chunks = []
    for agent_indices in evaluated_indices.split(agent_chunk_size):
        chunk_mask = torch.zeros_like(evaluated_mask_device)
        chunk_mask[agent_indices] = True
        distance_chunks.append(
            interaction_features.compute_distance_to_nearest_object(
                boxes=future_boxes,
                valid=future_valid,
                evaluated_object_mask=chunk_mask,
            )[0]
        )
        ttc_chunks.append(
            interaction_features.compute_time_to_collision_with_object_in_front(
                center_x=x.unsqueeze(0),
                center_y=y.unsqueeze(0),
                length=length[:, future_start:].unsqueeze(0),
                width=width[:, future_start:].unsqueeze(0),
                heading=heading.unsqueeze(0),
                valid=future_valid,
                evaluated_object_mask=chunk_mask,
                seconds_per_step=submission_specs.STEP_DURATION_SECONDS,
            )[0]
        )
        road_edge_chunks.append(
            map_metric_features.compute_distance_to_road_edge(
                boxes=future_boxes,
                valid=future_valid,
                evaluated_object_mask=chunk_mask,
                road_edge_polylines=road_edges,
            )[0]
        )

    distances_to_objects = torch.cat(distance_chunks, dim=0)
    collision_per_step = distances_to_objects < (
        interaction_features.COLLISION_DISTANCE_THRESHOLD
    )

    times_to_collision = torch.cat(ttc_chunks, dim=0)
    distances_to_road_edge = torch.cat(road_edge_chunks, dim=0)
    offroad_per_step = distances_to_road_edge > (
        map_metric_features.OFFROAD_DISTANCE_THRESHOLD
    )

    validity_mask = future_valid[evaluated_mask_device]
    placement = _placement_features(
        simulate_trajectories,
        num_agents=validity_mask.shape[0],
        num_future_steps=validity_mask.shape[1],
        evaluate_agent_ids=evaluate_agent_ids,
    )
    return MetricFeatures(
        object_id=simulate_trajectories.object_id[evaluated_mask],
        valid=validity_mask,
        linear_speed=linear_speed,
        linear_acceleration=linear_accel,
        angular_speed=angular_speed,
        angular_acceleration=angular_accel,
        distance_to_nearest_object=distances_to_objects,
        collision_per_step=collision_per_step,
        time_to_collision=times_to_collision,
        distance_to_road_edge=distances_to_road_edge,
        offroad_per_step=offroad_per_step,
        num_placement=placement[0][None, ...],
        num_removement=placement[1][None, ...],
        distance_placement=placement[2],
        distance_removement=placement[3],
        average_displacement_error=None,
    )
