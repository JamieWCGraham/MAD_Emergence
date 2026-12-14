"""Experiment configuration schema (the immutable, serialisable experiment definition)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InferenceConfig(_Strict):
    provider: Literal["mock", "ollama", "vllm"] = "mock"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    max_concurrency: int = Field(default=1, ge=1, le=256)
    request_timeout_s: float = Field(default=600.0, gt=0)
    collect_logprobs: bool = False


MAX_SYSTEM_PROMPT_CHARS = 20_000


def _blank_to_none(v: str | None) -> str | None:
    return v if v is not None and v.strip() else None


class ModelSpec(_Strict):
    id: str = Field(min_length=1)
    count: int = Field(ge=1, le=256)
    family: str | None = None  # resolved from the model registry when omitted
    # Overrides dynamics.system_prompt (and the built-in default) for every agent in this group.
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)

    @field_validator("system_prompt")
    @classmethod
    def _normalise_prompt(cls, v: str | None) -> str | None:
        return _blank_to_none(v)


class PopulationConfig(_Strict):
    models: list[ModelSpec] = Field(min_length=1)

    @property
    def size(self) -> int:
        return sum(m.count for m in self.models)


class TopologyConfig(_Strict):
    type: Literal["ring", "fully_connected", "custom"] = "ring"
    directed: bool = False
    # Only for type == "custom". Convention: A[i][j] = 1 => agent i receives from agent j.
    adjacency: list[list[int]] | None = None

    @model_validator(mode="after")
    def _custom_needs_adjacency(self) -> TopologyConfig:
        if self.type == "custom" and self.adjacency is None:
            raise ValueError("topology.type='custom' requires an 'adjacency' matrix")
        if self.type != "custom" and self.adjacency is not None:
            raise ValueError("'adjacency' is only allowed with topology.type='custom'")
        return self


class DynamicsConfig(_Strict):
    condition: Literal["debate"] = "debate"
    update: Literal["synchronous"] = "synchronous"
    rounds: int = Field(default=2, ge=0, le=50)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=16, le=32768)
    history_policy: Literal["previous_round"] = "previous_round"
    peer_order: Literal["fixed", "randomized"] = "fixed"
    reasoning_visibility: Literal["full", "answer_only"] = "full"
    prompt_version: Literal["v1"] = "v1"
    # Default system prompt for all agents (None = the built-in prompt of ``prompt_version``).
    # A ModelSpec.system_prompt takes precedence for the agents of that group.
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)

    @field_validator("system_prompt")
    @classmethod
    def _normalise_prompt(cls, v: str | None) -> str | None:
        return _blank_to_none(v)


class CustomQuestion(_Strict):
    id: str | None = None
    question: str = Field(min_length=1)
    answer: str | None = None  # optional ground truth (never shown to models)


class BenchmarkConfig(_Strict):
    name: Literal["custom", "synthetic", "synthetic_hard"] = "synthetic"
    split: str = "test"
    sample_size: int | None = Field(default=None, ge=1)
    questions: list[CustomQuestion] | None = None

    @model_validator(mode="after")
    def _custom_needs_questions(self) -> BenchmarkConfig:
        if self.name == "custom" and not self.questions:
            raise ValueError("benchmark.name='custom' requires at least one question")
        if self.name != "custom" and self.questions:
            raise ValueError("'questions' is only allowed with benchmark.name='custom'")
        return self


class AggregationConfig(_Strict):
    method: Literal["majority_vote"] = "majority_vote"
    tie_break: Literal["seeded_random", "lexicographic", "first"] = "seeded_random"


class ExperimentConfig(_Strict):
    name: str = Field(default="untitled", min_length=1, max_length=200)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    population: PopulationConfig
    topology: TopologyConfig = Field(default_factory=TopologyConfig)
    dynamics: DynamicsConfig = Field(default_factory=DynamicsConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)

    @model_validator(mode="after")
    def _adjacency_matches_population(self) -> ExperimentConfig:
        adj = self.topology.adjacency
        if adj is not None:
            n = self.population.size
            if len(adj) != n or any(len(row) != n for row in adj):
                raise ValueError(f"custom adjacency must be {n}x{n} to match the population size")
        return self
