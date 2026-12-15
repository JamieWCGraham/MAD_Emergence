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
    configured_adjacency: np.ndarray | None = (
        None  # what `topology` specifies (== adjacency for debate)
    )

    @property
    def estimated_calls(self) -> int:
        return len(self.agents) * len(self.items) * (self.config.dynamics.rounds + 1)


def prepare(config: ExperimentConfig) -> Prepared:
    """Build everything derivable from the config. Raises ``ValueError`` if inconsistent."""
    agents = build_population(config)
    configured = build_adjacency(config.topology, len(agents))
    # Only debate communicates. The controls run on the empty graph, so the manifest's adjacency
    # (and every derived edge table) records what actually reached the agents' prompts.
    adjacency = configured if config.dynamics.condition == "debate" else np.zeros_like(configured)
    items = load_benchmark(config.benchmark, config.seed)
    if not items:
        raise ValueError("benchmark produced no questions")
    return Prepared(
        config=config,
        agents=agents,
        adjacency=adjacency,
        items=items,
        diagnostics=diagnostics(adjacency, config.topology.directed),
        configured_adjacency=configured,
    )


def validate(config: ExperimentConfig) -> dict[str, Any]:
    """Resolved preview of an experiment (used by the UI before launching)."""
    p = prepare(config)
    cond = config.dynamics.condition
    warnings: list[str] = []
    if len(p.agents) > MAX_RECOMMENDED_AGENTS:
        warnings.append(
            f"Population of {len(p.agents)} exceeds the {MAX_RECOMMENDED_AGENTS} agents the "
            "initial release was designed for."
        )
    if cond == "debate" and p.diagnostics["connected_components"] > 1:
        warnings.append("The interaction graph has more than one connected component.")
    if config.dynamics.rounds == 0 and cond != "independent":
        warnings.append("rounds=0: agents answer independently and never interact.")
    if cond != "debate" and p.configured_adjacency is not None and p.configured_adjacency.any():
        warnings.append(
            f"condition '{cond}' has no communication: the configured topology is recorded but "
            "not used (agents run on the empty graph)."
        )
    if cond != "debate" and config.dynamics.temperature == 0.0 and config.dynamics.rounds > 0:
        warnings.append(
            "temperature=0 with this condition: repeated samples/revisions of one agent are "
            "(near-)deterministic, so the control collapses toward a single answer."
        )
    if not any(i.ground_truth for i in p.items):
        warnings.append("No ground truth supplied: accuracy metrics will be unavailable.")
    if config.inference.max_concurrency == 1 and p.estimated_calls > 200:
        warnings.append("Large run with max_concurrency=1; consider raising concurrency.")
    inf = config.inference
    if inf.max_retries == 0 and p.estimated_calls > 200 and inf.provider != "mock":
        warnings.append("max_retries=0: a transient network error will mark that call as failed.")
    if inf.structured_output and inf.provider == "ollama":
        warnings.append(
            "structured_output needs Ollama >= 0.5 (JSON-schema response_format); older "
            "servers ignore it and responses will be reported as parse failures."
        )
    default_prompt = default_system_prompt(config.dynamics.prompt_version)
    custom = {a.system_prompt for a in p.agents if a.system_prompt != default_prompt}
    if not inf.structured_output and any(ANSWER_MARKER not in prompt for prompt in custom):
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
                "endpoint": a.endpoint,
                "system_role": a.system_role,
            }
            for a in p.agents
        ],
        "adjacency": p.adjacency.tolist(),
        "diagnostics": p.diagnostics,
        "n_questions": len(p.items),
        "condition": cond,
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
        # Everything that defines how inference was requested (secrets are never serialised).
        "inference": {
            **cfg.inference.model_dump(mode="json"),
            "sampling": {
                "temperature": cfg.dynamics.temperature,
                "top_p": cfg.dynamics.top_p,
                "max_tokens": cfg.dynamics.max_tokens,
                "seed": "per-request, derived from the master seed (see turn request_params)",
            },
        },
        "prompt_template_version": cfg.dynamics.prompt_version or TEMPLATE_VERSION,
        "condition": cfg.dynamics.condition,
        "benchmark": {
            "name": cfg.benchmark.name,
            "split": cfg.benchmark.split,
            "revision": p.items[0].dataset_revision,
            "question_ids": [i.question_id for i in p.items],
            "sampling": (
                "pinned question_ids"
                if cfg.benchmark.question_ids
                else f"seeded uniform sample (n={cfg.benchmark.sample_size})"
                if cfg.benchmark.sample_size
                else "full split"
            ),
        },
        "analysis": cfg.analysis.model_dump(mode="json"),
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
                "endpoint": a.endpoint,
                "system_role": a.system_role,
                "system_prompt": a.system_prompt,
            }
            for a in p.agents
        ],
        "adjacency": p.adjacency.tolist(),
        "configured_adjacency": (
            p.configured_adjacency.tolist() if p.configured_adjacency is not None else None
        ),
        "adjacency_convention": "A[i][j] = 1 means agent i receives information from agent j",
        "graph_diagnostics": p.diagnostics,
        "estimated_calls": p.estimated_calls,
        "sessions": [],
    }


def create_run(store: RunStore, config: ExperimentConfig) -> str:
    p = prepare(config)
    questions = [i.to_dict() for i in p.items]
    return store.create_run(config, build_manifest(p), questions)
