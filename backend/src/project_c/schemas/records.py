"""Persisted observation records (one line of trajectories.jsonl per question-round)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ParseStatus = Literal["ok", "parse_failure", "error"]
Transition = Literal[
    "correction", "corruption", "stay_correct", "stay_incorrect", "invalid", "unknown"
]


class PeerView(BaseModel):
    """What an agent was shown about one neighbour (previous-round state)."""

    agent_id: str
    answer: str | None
    text: str


class AgentTurn(BaseModel):
    agent_id: str
    model: str
    family: str
    round: int
    # Exact inference input
    messages: list[dict[str, str]]
    request_params: dict[str, Any]
    own_previous_text: str | None = None
    peers_seen: list[PeerView] = Field(default_factory=list)
    # Raw output and parsed output are stored separately
    raw_text: str = ""
    reasoning: str = ""
    answer: str | None = None  # canonical normalised answer
    answer_raw: str | None = None  # answer string as written by the model
    parse_status: ParseStatus = "ok"
    error: str | None = None
    # Evaluation
    correct: bool | None = None  # None: no ground truth or invalid response
    previous_answer: str | None = None
    previous_correct: bool | None = None
    transition: Transition | None = None  # None at round 0
    # Accounting
    provider: str = ""
    endpoint: str | None = None  # named endpoint that served the call (None = default)
    attempts: int = 1  # 1 = no retry; failed attempts are listed in ``retry_log``
    retry_log: list[dict[str, Any]] = Field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    stop_reason: str | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)
    unsupported: list[str] = Field(default_factory=list)
    logprobs: Any | None = None


class RoundRecord(BaseModel):
    run_id: str
    question_id: str
    round: int
    agents: list[AgentTurn]
