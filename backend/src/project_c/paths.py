"""Filesystem locations used by the platform."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("PROJECT_C_ROOT")
    if env:
        return Path(env).resolve()
    # backend/src/project_c/paths.py -> repository root
    return Path(__file__).resolve().parents[3]


def results_dir() -> Path:
    env = os.environ.get("PROJECT_C_RESULTS_DIR")
    return Path(env).resolve() if env else repo_root() / "results"


def configs_dir() -> Path:
    return repo_root() / "configs"


def data_cache_dir() -> Path:
    """Where downloaded benchmark datasets are cached (git-ignored, never part of a run)."""
    env = os.environ.get("PROJECT_C_DATA_DIR")
    return Path(env).resolve() if env else repo_root() / ".cache" / "datasets"
