"""Compatibility loader for RTE artifacts created before package cleanup."""

from __future__ import annotations

import importlib
import pickle
import warnings
from pathlib import Path
from typing import BinaryIO, Any


LEGACY_MODULES = {
    "infgen.metrics.compute_metrics": "src.rosettasim.eval.rte.features",
    "infgen.metrics.rte_compute_metrics": "src.rosettasim.eval.rte.features",
    "infgen.metrics.rte_metrics": "src.rosettasim.eval.rte.metrics",
    "infgen.metrics.rte_waymax_utils": "src.rosettasim.eval.rte.waymax",
    "infgen.metrics.protos.long_metrics_pb2": (
        "src.rosettasim.eval.rte.protos.long_metrics_pb2"
    ),
    "infgen.metrics.protos.map_pb2": "src.rosettasim.eval.rte.protos.map_pb2",
    "infgen.metrics.protos.scenario_pb2": (
        "src.rosettasim.eval.rte.protos.scenario_pb2"
    ),
}

_warned = False


class RTEUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        replacement = LEGACY_MODULES.get(module)
        if replacement is None:
            return super().find_class(module, name)

        global _warned
        if not _warned:
            warnings.warn(
                "Loading legacy RTE pickle paths; consider regenerating artifacts "
                "with scripts/preprocess/global_feature_preprocess.sh.",
                RuntimeWarning,
                stacklevel=2,
            )
            _warned = True
        return getattr(importlib.import_module(replacement), name)


def load_pickle(file_obj: BinaryIO) -> Any:
    """Load current or legacy RTE pickle data from an open binary file."""
    return RTEUnpickler(file_obj).load()


def load_pickle_file(path: str | Path) -> Any:
    with Path(path).open("rb") as file_obj:
        return load_pickle(file_obj)
