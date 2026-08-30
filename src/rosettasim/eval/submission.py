"""Build WOSAC submission shards from completed rollout shards."""

from __future__ import annotations

import pickle
import tarfile
from pathlib import Path

from tqdm import tqdm
from waymo_open_dataset.protos import sim_agents_submission_pb2


class SubmissionWriter:
    def __init__(self, output_dir: str | Path, method_name: str) -> None:
        self.output_dir = Path(output_dir) / "wosac_submission"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.method_name = method_name
        self.rollouts = []
        self.scenario_ids = set()
        self.shard_index = 0

    def add(self, scenario_rollouts) -> None:
        for rollout in scenario_rollouts:
            if rollout.scenario_id in self.scenario_ids:
                continue
            self.scenario_ids.add(rollout.scenario_id)
            self.rollouts.append(rollout)
            if len(self.rollouts) > 300:
                self._write_shard()

    def _write_shard(self) -> None:
        submission = sim_agents_submission_pb2.SimAgentsChallengeSubmission(
            scenario_rollouts=self.rollouts,
            submission_type=(
                sim_agents_submission_pb2.SimAgentsChallengeSubmission
                .SIM_AGENTS_SUBMISSION
            ),
            account_name="xly",
            unique_method_name=self.method_name,
            authors=["xly"],
            affiliation="HKU",
            description="RosettaSim",
            method_link="https://github.com/",
            uses_lidar_data=False,
            uses_camera_data=False,
            uses_public_model_pretraining=True,
            num_model_parameters="7M",
            acknowledge_complies_with_closed_loop_requirement=True,
        )
        path = self.output_dir / f"submission.binproto-{self.shard_index:05d}"
        path.write_bytes(submission.SerializeToString())
        self.rollouts.clear()
        self.shard_index += 1

    def close(self) -> Path:
        if self.rollouts:
            self._write_shard()
        shard_paths = sorted(self.output_dir.iterdir())
        archive_path = self.output_dir.with_suffix(".tar.gz")
        with tarfile.open(archive_path, "w:gz") as archive:
            for path in shard_paths:
                archive.add(path, arcname=f"{path.name}-of-{len(shard_paths):05d}")
        return archive_path


def generate_submission(
    shards_dir: str | Path,
    output_dir: str | Path,
    method_name: str,
) -> Path:
    writer = SubmissionWriter(output_dir, method_name)
    shard_paths = sorted(Path(shards_dir).glob("metrics_shard_*.pkl"))
    if not shard_paths:
        raise RuntimeError(f"No rollout shards found in {shards_dir}")
    for path in tqdm(shard_paths, desc="Submission shards"):
        with path.open("rb") as file_obj:
            writer.add(pickle.load(file_obj)["rollouts"])
    return writer.close()
