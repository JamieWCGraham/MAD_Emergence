"""Experiment suites: one base configuration expanded into controlled variants.

A suite file is YAML::

    name: du2023_gsm8k
    description: free text
    base: {...}                 # a complete experiment config (or ``base_file: path.yaml``)
    reference: debate_full      # variant used as the comparison reference (default: first)
    variants:
      - name: debate_full
        set: {dynamics.condition: debate, topology.type: fully_connected}
      - name: independent_matched
        set: {dynamics.condition: independent_matched}

Each variant is the base with its dotted-path ``set`` overrides applied, validated as an ordinary
``ExperimentConfig`` and named ``<suite>/<variant>``. Because question sampling depends only on
``seed``, ``benchmark.name/split`` and ``sample_size``, every variant sees the identical
questions unless it overrides one of those, which is what makes the runs pairable.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from project_c.schemas.config import ExperimentConfig


def _set_path(doc: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = doc
    for key in keys[:-1]:
        nxt = cur.setdefault(key, {})
        if not isinstance(nxt, dict):
            raise ValueError(f"cannot set '{dotted}': '{key}' is not a mapping")
        cur = nxt
    cur[keys[-1]] = value


def expand_suite(path: Path) -> tuple[dict[str, Any], list[tuple[str, ExperimentConfig]]]:
    """Returns ``(suite_info, [(variant_name, config), ...])``."""
    path = Path(path)
    doc = yaml.safe_load(path.read_text()) or {}
    unknown = set(doc) - {"name", "description", "base", "base_file", "reference", "variants"}
    if unknown:
        raise ValueError(f"unknown suite keys: {sorted(unknown)}")
    if ("base" in doc) == ("base_file" in doc):
        raise ValueError("a suite needs exactly one of 'base' or 'base_file'")
    base = doc.get("base")
    if base is None:
        base = yaml.safe_load((path.parent / doc["base_file"]).read_text())
    variants = doc.get("variants") or []
    if not variants:
        raise ValueError("a suite needs at least one variant")
    suite_name = doc.get("name") or path.stem
    out: list[tuple[str, ExperimentConfig]] = []
    seen: set[str] = set()
    for v in variants:
        name = v.get("name")
        if not name or name in seen:
            raise ValueError(f"variant names must be present and unique (got {name!r})")
        seen.add(name)
        cfg = copy.deepcopy(base)
        for dotted, value in (v.get("set") or {}).items():
            _set_path(cfg, dotted, value)
        cfg["name"] = f"{suite_name}/{name}"
        out.append((name, ExperimentConfig.model_validate(cfg)))
    reference = doc.get("reference") or out[0][0]
    if reference not in seen:
        raise ValueError(f"reference '{reference}' is not a variant of the suite")
    return {
        "name": suite_name,
        "description": doc.get("description", ""),
        "reference": reference,
    }, out
