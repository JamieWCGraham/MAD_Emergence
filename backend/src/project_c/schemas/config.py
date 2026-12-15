"""Experiment configuration schema (the immutable, serialisable experiment definition)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


DEFAULT_ENDPOINT = "default"


class EndpointConfig(_Strict):
    """An additional named inference endpoint (e.g. a second vLLM server for another model).

    Agents are routed to it via ``ModelSpec.endpoint``. Unset optional fields inherit from the
    top-level :class:`InferenceConfig`. Secrets are never persisted: ``api_key`` is excluded
    from serialisation; ``api_key_env`` stores only the *name* of an environment variable.
    """

    provider: Literal["mock", "ollama", "vllm"]
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    api_key_env: str | None = None
    max_concurrency: int | None = Field(default=None, ge=1, le=256)
    request_timeout_s: float | None = Field(default=None, gt=0)
    context_length: int | None = Field(default=None, ge=1)
    # Declared (not detected) quantisation of the served weights, e.g. "awq", "fp8", "Q4_K_M".
    quantization: str | None = None


class InferenceConfig(_Strict):
    provider: Literal["mock", "ollama", "vllm"] = "mock"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    api_key_env: str | None = (
        None  # name of the env var holding the key (default PROJECT_C_API_KEY)
    )
    max_concurrency: int = Field(default=1, ge=1, le=256)  # in-flight requests *per endpoint*
    request_timeout_s: float = Field(default=600.0, gt=0)
    collect_logprobs: bool = False
    # Retries re-send the identical request (same seed and parameters). 0 = fail on first error.
    max_retries: int = Field(default=0, ge=0, le=10)
    retry_backoff_s: float = Field(default=1.0, ge=0)
    # Ask the provider for schema-constrained JSON ({"reasoning", "answer"}) instead of parsing
    # a free-text ``ANSWER:`` line. Identical request format for Ollama and vLLM.
    structured_output: bool = False
    # Expected context window of the default endpoint (verified against vLLM's max_model_len).
    context_length: int | None = Field(default=None, ge=1)
    quantization: str | None = None  # declared, see EndpointConfig
    # Extra named endpoints for heterogeneous populations (``ModelSpec.endpoint``).
    endpoints: dict[str, EndpointConfig] = Field(default_factory=dict)

    def context_length_for(self, endpoint: str | None) -> int | None:
        """Declared context window of a named endpoint (None = the default endpoint)."""
        return self.context_length if endpoint is None else self.endpoints[endpoint].context_length

    @field_validator("endpoints")
    @classmethod
    def _reserved_names(cls, v: dict[str, EndpointConfig]) -> dict[str, EndpointConfig]:
        if DEFAULT_ENDPOINT in v:
            raise ValueError(f"'{DEFAULT_ENDPOINT}' is reserved for the top-level endpoint")
        return v


MAX_SYSTEM_PROMPT_CHARS = 20_000


def _blank_to_none(v: str | None) -> str | None:
    return v if v is not None and v.strip() else None


class ModelSpec(_Strict):
    id: str = Field(min_length=1)
    count: int = Field(ge=1, le=256)
    family: str | None = None  # resolved from the model registry when omitted
    # Name of an entry in ``inference.endpoints``; None = the top-level (default) endpoint.
    endpoint: str | None = None
    # Overrides dynamics.system_prompt (and the built-in default) for every agent in this group.
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    # How the system prompt is delivered. None = the model registry's setting (default native).
    # "merge_into_user" prepends it to the first user message for chat templates that reject a
    # system role (Gemma-2 on vLLM).
    system_role: Literal["native", "merge_into_user"] | None = None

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


Condition = Literal["debate", "independent", "independent_matched", "private_revision"]

CONDITIONS: list[dict[str, str]] = [
    {
        "name": "debate",
        "label": "Debate",
        "description": "Agents revise after reading their graph neighbours' previous-round "
        "responses (fully connected or topologically constrained, per `topology`).",
    },
    {
        "name": "independent",
        "label": "Independent sampling",
        "description": "One independent answer per agent, aggregated by plurality vote. "
        "No communication; requires rounds = 0.",
    },
    {
        "name": "independent_matched",
        "label": "Call-matched independent sampling",
        "description": "Every agent draws rounds + 1 independent samples (no communication): "
        "exactly the generation calls of a debate with the same population and rounds. "
        "Token-matched points are derived at analysis time.",
    },
    {
        "name": "private_revision",
        "label": "Private self-revision",
        "description": "Agents revise their own previous response without seeing any peer: "
        "the debate protocol with the communication removed.",
    },
]


class DynamicsConfig(_Strict):
    condition: Condition = "debate"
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
    name: Literal["custom", "synthetic", "synthetic_hard", "mmlu_pro", "gsm8k"] = "synthetic"
    split: str = "test"
    # Seeded uniform sample of the split (deterministic given ``ExperimentConfig.seed``).
    sample_size: int | None = Field(default=None, ge=1)
    # Alternatively pin the exact questions (in this order). Mutually exclusive with
    # ``sample_size``; ``project-c freeze`` writes this for any finished run.
    question_ids: list[str] | None = Field(default=None, min_length=1)
    questions: list[CustomQuestion] | None = None

    @model_validator(mode="after")
    def _custom_needs_questions(self) -> BenchmarkConfig:
        if self.name == "custom" and not self.questions:
            raise ValueError("benchmark.name='custom' requires at least one question")
        if self.name != "custom" and self.questions:
            raise ValueError("'questions' is only allowed with benchmark.name='custom'")
        if self.question_ids is not None:
            if self.sample_size is not None:
                raise ValueError("'question_ids' and 'sample_size' are mutually exclusive")
            if len(set(self.question_ids)) != len(self.question_ids):
                raise ValueError("'question_ids' must be unique")
        return self


class AggregationConfig(_Strict):
    method: Literal["majority_vote"] = "majority_vote"
    tie_break: Literal["seeded_random", "lexicographic", "first"] = "seeded_random"
    # Near-consensus variants of erroneous consensus: the share of *all* agents that must agree
    # on one incorrect answer (unanimity, 1.0, is always reported).
    near_consensus_thresholds: list[float] = Field(default_factory=lambda: [0.75])

    @field_validator("near_consensus_thresholds")
    @classmethod
    def _thresholds(cls, v: list[float]) -> list[float]:
        if any(not 0.5 < t < 1.0 for t in v):
            raise ValueError("near_consensus_thresholds must lie in (0.5, 1.0); 1.0 is implicit")
        return sorted(set(v))


class AnalysisConfig(_Strict):
    """Statistical settings of the computed metrics (stored with the run for reproducibility)."""

    bootstrap_samples: int = Field(default=2000, ge=100, le=100_000)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    # Fewer scored questions than this: no interval is reported (never fabricated).
    min_questions_for_ci: int = Field(default=10, ge=2)


class ExperimentConfig(_Strict):
    name: str = Field(default="untitled", min_length=1, max_length=200)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    population: PopulationConfig
    topology: TopologyConfig = Field(default_factory=TopologyConfig)
    dynamics: DynamicsConfig = Field(default_factory=DynamicsConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @model_validator(mode="after")
    def _condition_rounds(self) -> ExperimentConfig:
        if self.dynamics.condition == "independent" and self.dynamics.rounds != 0:
            raise ValueError(
                "condition 'independent' draws one sample per agent and needs rounds = 0; use "
                "'independent_matched' for rounds + 1 samples per agent"
            )
        return self

    @model_validator(mode="after")
    def _endpoints_exist(self) -> ExperimentConfig:
        for spec in self.population.models:
            if spec.endpoint is not None and spec.endpoint not in self.inference.endpoints:
                known = ", ".join(sorted(self.inference.endpoints)) or "(none defined)"
                raise ValueError(
                    f"model '{spec.id}' uses unknown endpoint '{spec.endpoint}'; known: {known}"
                )
        return self

    @model_validator(mode="after")
    def _adjacency_matches_population(self) -> ExperimentConfig:
        adj = self.topology.adjacency
        if adj is not None:
            n = self.population.size
            if len(adj) != n or any(len(row) != n for row in adj):
                raise ValueError(f"custom adjacency must be {n}x{n} to match the population size")
        return self
