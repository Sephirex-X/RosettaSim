"""Resolve optional source dependencies kept outside the RosettaSim package."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT = PROJECT_ROOT / "third_party"


def require_third_party(name: str, *, expose_repo_root: bool = False) -> Path:
    """Make a pinned third-party checkout importable and return its path."""
    path = THIRD_PARTY_ROOT / name
    if not path.is_dir():
        raise RuntimeError(
            f"Missing third-party dependency: {path}. "
            "Run `bash scripts/setup_third_party.sh` from the repository root."
        )

    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    if expose_repo_root and str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def require_scenario_dreamer() -> Path:
    # ScenarioDreamer uses both package imports and historical top-level `utils` imports.
    return require_third_party("scenario_dreamer", expose_repo_root=True)


def require_trajtok() -> Path:
    return require_third_party("trajtok", expose_repo_root=True)


def require_waymax() -> Path:
    path = THIRD_PARTY_ROOT / "waymax"
    if not path.is_dir():
        raise RuntimeError(
            f"Missing optional Waymax dependency: {path}. "
            "Run `bash scripts/setup_third_party.sh --with-waymax`."
        )
    return require_third_party("waymax")
