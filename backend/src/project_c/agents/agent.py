"""Agents and populations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from project_c.agents.registry import load_registry, resolve_family, resolve_system_role
from project_c.schemas.config import ExperimentConfig, PopulationConfig
from project_c.schemas.records import AgentTurn


@dataclass(frozen=True)
class AgentSnapshot:
    """Immutable view of an agent's committed state at the end of a round."""

    agent_id: str
    answer: str | None
    reasoning: str
    text: str  # full visible response text (without think-block), incl. final answer line
    correct: bool | None


@dataclass
class Agent:
    """An independent language-model instance with its own state and interaction history.

    Several agents may share the same underlying model weights (same ``model``); they never
    share state.
    """

    agent_id: str
    index: int
    family: str
    model: str  # checkpoint identifier
    temperature: float
    top_p: float
    max_tokens: int
    system_prompt: str  # effective system prompt (group override > global default > built-in)
    endpoint: str | None = None  # named inference endpoint (None = default endpoint)
    system_role: str = "native"  # "merge_into_user" for chat templates without a system role
    answer: str | None = None
    reasoning: str = ""
    text: str = ""
    correct: bool | None = None
    confidence: float | None = None  # reserved for logprob-derived confidence
    historical_answers: list[str | None] = field(default_factory=list)
    historical_reasoning: list[str] = field(default_factory=list)
    interaction_history: list[dict[str, Any]] = field(default_factory=list)

    def snapshot(self) -> AgentSnapshot:
        return AgentSnapshot(self.agent_id, self.answer, self.reasoning, self.text, self.correct)

    def commit(self, turn: AgentTurn) -> None:
        """Adopt the result of a completed round (called for all agents simultaneously)."""
        if turn.round > 0:
            self.historical_answers.append(self.answer)
            self.historical_reasoning.append(self.reasoning)
        self.interaction_history.append(
            {
                "round": turn.round,
                "peers_seen": [p.agent_id for p in turn.peers_seen],
                "answer": turn.answer,
            }
        )
        self.answer = turn.answer
        self.reasoning = turn.reasoning
        self.text = _visible_text(turn)
        self.correct = turn.correct


def _visible_text(turn: AgentTurn) -> str:
    if turn.answer_raw is not None:
        return f"{turn.reasoning}\nANSWER: {turn.answer_raw}".strip()
    return turn.reasoning


def build_population(config: ExperimentConfig) -> list[Agent]:
    """Instantiate agents in the order models are listed (a0..a{n-1}).

    Agent order determines graph node order, so the same config always yields the same
    placement of model families on the network.
    """
    return build_population_from(config.population, config)


def build_population_from(pop: PopulationConfig, config: ExperimentConfig) -> list[Agent]:
    # Imported lazily: project_c.dynamics imports this module (via synchronous.py).
    from project_c.dynamics.prompts import resolve_system_prompt

    registry = load_registry()
    dyn = config.dynamics
    agents: list[Agent] = []
    for spec in pop.models:
        family = resolve_family(spec.id, spec.family, registry)
        system_role = resolve_system_role(spec.id, spec.system_role, registry)
        system_prompt = resolve_system_prompt(
            spec.system_prompt or dyn.system_prompt, dyn.prompt_version
        )
        for _ in range(spec.count):
            i = len(agents)
            agents.append(
                Agent(
                    agent_id=f"a{i}",
                    index=i,
                    family=family,
                    model=spec.id,
                    temperature=config.dynamics.temperature,
                    top_p=config.dynamics.top_p,
                    max_tokens=config.dynamics.max_tokens,
                    system_prompt=system_prompt,
                    endpoint=spec.endpoint,
                    system_role=system_role,
                )
            )
    return agents
