from __future__ import annotations

from pathlib import Path

import pytest

from project_c.schemas.config import (
    BenchmarkConfig,
    CustomQuestion,
    DynamicsConfig,
    ExperimentConfig,
    InferenceConfig,
    ModelSpec,
    PopulationConfig,
    TopologyConfig,
)
from project_c.storage.store import RunStore


def make_config(**overrides) -> ExperimentConfig:
    base = {
        "name": "test",
        "seed": 3,
        "inference": InferenceConfig(provider="mock", max_concurrency=4),
        "population": PopulationConfig(
            models=[ModelSpec(id="mock-a", count=2), ModelSpec(id="mock-b", count=2)]
        ),
        "topology": TopologyConfig(type="ring"),
        "dynamics": DynamicsConfig(rounds=2),
        "benchmark": BenchmarkConfig(name="synthetic", sample_size=4),
    }
    base.update(overrides)
    return ExperimentConfig(**base)


def custom_benchmark(*pairs: tuple[str, str | None]) -> BenchmarkConfig:
    return BenchmarkConfig(
        name="custom", questions=[CustomQuestion(question=q, answer=a) for q, a in pairs]
    )


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "results")
