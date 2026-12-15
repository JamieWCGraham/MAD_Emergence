"""Model registry loaded from configs/models.yaml."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from project_c.paths import configs_dir


@lru_cache(maxsize=8)
def _load(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text()) or {}
    return list(data.get("models", []))


def load_registry(path: Path | None = None) -> list[dict[str, Any]]:
    return _load(str(path or configs_dir() / "models.yaml"))


def infer_family(model_id: str) -> str:
    """Fallback family inference: text before the first ':' / '/' with size suffixes removed."""
    base = model_id.split("/")[-1].split(":")[0]
    base = re.sub(r"[-_.]?\d+(\.\d+)?[bm]?$", "", base) or base
    return base.lower()


def resolve_family(model_id: str, explicit: str | None, registry: list[dict[str, Any]]) -> str:
    if explicit:
        return explicit
    for entry in registry:
        if entry["id"] == model_id and entry.get("family"):
            return str(entry["family"])
    return infer_family(model_id)


def resolve_system_role(model_id: str, explicit: str | None, registry: list[dict[str, Any]]) -> str:
    """``native`` unless the user or the model registry says the chat template rejects a system
    message (``merge_into_user``)."""
    if explicit:
        return explicit
    for entry in registry:
        if entry["id"] == model_id and entry.get("system_role"):
            return str(entry["system_role"])
    return "native"
