"""Experiment preparation: validation, previews, provenance manifests and run creation."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from project_c import __version__
from project_c.agents.agent import Agent, build_population
from project_c.benchmarks.base import BenchmarkItem, load_benchmark
from project_c.dynamics.prompts import ANSWER_MARKER, TEMPLATE_VERSION, default_system_prompt
from project_c.metrics.core import family_entropy
from project_c.schemas.config import ExperimentConfig
from project_c.storage.store import RunStore, git_info, now_iso
from project_c.topology.graphs import build_adjacency, diagnostics

MAX_RECOMMENDED_AGENTS = 32


@dataclass
class Prepared:
    config: ExperimentConfig
    agents: list[Agent]  # template population (fresh copies are built per question)
    adjacency: np.ndarray
    items: list[BenchmarkItem]
    diagnostics: dict[str, Any]

    @property
    def estimated_calls(self) -> int:
        return len(self.agents) * len(self.items) * (self.config.dynamics.rounds + 1)


def prepare(config: ExperimentConfig) -> Prepared:
    """Build everything derivable from the config. Raises ``ValueError`` if inconsistent."""
    agents = build_population(config)
    adjacency = build_adjacency(config.topology, len(agents))
    items = load_benchmark(config.benchmark, config.seed)
    if not items:
        raise ValueError("benchmark produced no questions")
    return Prepared(
        config=config,
        agents=agents,
        adjacency=adjacency,
        items=items,
        diagnostics=diagnostics(adjacency, config.topology.directed),
    )


def validate(config: ExperimentConfig) -> dict[str, Any]:
    """Resolved preview of an experiment (used by the UI before launching)."""
    p = prepare(config)
    warnings: list[str] = []
    if len(p.agents) > MAX_RECOMMENDED_AGENTS:
        warnings.append(
            f"Population of {len(p.agents)} exceeds the {MAX_RECOMMENDED_AGENTS} agents the "
            "initial release was designed for."
        )
    if p.diagnostics["connected_components"] > 1:
        warnings.append("The interaction graph has more than one connected component.")
    if config.dynamics.rounds == 0:
        warnings.append("rounds=0: agents answer independently and never interact.")
    if not any(i.ground_truth for i in p.items):
        warnings.append("No ground truth supplied: accuracy metrics will be unavailable.")
    if config.inference.max_concurrency == 1 and p.estimated_calls > 200:
        warnings.append("Large run with max_concurrency=1; consider raising concurrency.")
    default_prompt = default_system_prompt(config.dynamics.prompt_version)
    custom = {a.system_prompt for a in p.agents if a.system_prompt != default_prompt}
    if any(ANSWER_MARKER not in prompt for prompt in custom):
        warnings.append(
            f"A custom system prompt does not mention '{ANSWER_MARKER}'. Answers are only "
            f"extracted from a final line of the form '{ANSWER_MARKER} <answer>', so those "
            "agents may produce unparseable responses."
        )
    return {
        "valid": True,
        "agents": [
            {
                "id": a.agent_id,
                "model": a.model,
                "family": a.family,
                "system_prompt": a.system_prompt,
                "custom_system_prompt": a.system_prompt != default_prompt,
            }
            for a in p.agents
        ],
        "adjacency": p.adjacency.tolist(),
        "diagnostics": p.diagnostics,
        "n_questions": len(p.items),
        "estimated_calls": p.estimated_calls,
        "family_entropy_bits": family_entropy([a.family for a in p.agents]),
        "warnings": warnings,
    }


def config_hash(config: ExperimentConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def build_manifest(p: Prepared) -> dict[str, Any]:
    cfg = p.config
    return {
        "created_at": now_iso(),
        "config_hash": config_hash(cfg),
        "project_c_version": __version__,
        "git": git_info(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "inference": {"provider": cfg.inference.provider, "base_url": cfg.inference.base_url},
        "prompt_template_version": cfg.dynamics.prompt_version or TEMPLATE_VERSION,
        "benchmark": {
            "name": cfg.benchmark.name,
            "split": cfg.benchmark.split,
            "revision": p.items[0].dataset_revision,
            "question_ids": [i.question_id for i in p.items],
        },
        "seeds": {
            "master": cfg.seed,
            "note": "Graph topologies are deterministic; all other randomness (peer order, "
            "request seeds, tie-breaks, benchmark sampling) is derived from the master seed.",
        },
        "population": [
            {
                "id": a.agent_id,
                "model": a.model,
                "family": a.family,
                "system_prompt": a.system_prompt,
            }
            for a in p.agents
        ],
        "adjacency": p.adjacency.tolist(),
        "adjacency_convention": "A[i][j] = 1 means agent i receives information from agent j",
        "graph_diagnostics": p.diagnostics,
        "estimated_calls": p.estimated_calls,
        "sessions": [],
    }


def create_run(store: RunStore, config: ExperimentConfig) -> str:
    p = prepare(config)
    questions = [i.to_dict() for i in p.items]
    return store.create_run(config, build_manifest(p), questions)
