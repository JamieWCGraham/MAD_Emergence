"""Synchronous discrete-time debate dynamics.

One round proceeds as follows:

1. **Freeze** every agent's committed state (immutable snapshots).
2. **Plan**: build every agent's prompt purely from the frozen snapshots (own previous
   response + previous-round responses of its in-neighbours under ``A[i, j] = 1``).
   All prompts exist before any generation starts, so no current-round output can leak
   into any prompt, regardless of scheduling or concurrency.
3. **Generate** independently (bounded concurrency).
4. **Parse and evaluate** each response.
5. The caller **commits** all turns simultaneously via :func:`commit_round` and persists them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from project_c.agents.agent import Agent, AgentSnapshot
from project_c.benchmarks.base import BenchmarkItem
from project_c.dynamics.prompts import (
    PeerMessage,
    build_initial_messages,
    build_revision_messages,
)
from project_c.evaluation.answers import answers_match, extract_answer
from project_c.inference.base import (
    InferenceError,
    InferenceProvider,
    InferenceRequest,
)
from project_c.metrics.core import transition_label
from project_c.schemas.config import ExperimentConfig
from project_c.schemas.records import AgentTurn, PeerView
from project_c.topology.graphs import in_neighbours
from project_c.utils.seeding import derive_rng, derive_seed

OnCall = Callable[[AgentTurn], Awaitable[None] | None]


@dataclass(frozen=True)
class PlannedTurn:
    agent: Agent
    request: InferenceRequest
    own_previous_text: str | None
    peers: tuple[PeerView, ...]
    previous: AgentSnapshot | None


def plan_round(
    *,
    round_idx: int,
    question: BenchmarkItem,
    agents: list[Agent],
    adjacency: np.ndarray,
    config: ExperimentConfig,
) -> list[PlannedTurn]:
    """Build every agent's inference request from frozen previous-round state only."""
    frozen = {a.agent_id: a.snapshot() for a in agents}  # step 1: freeze
    by_index = {a.index: a for a in agents}
    dyn = config.dynamics
    plans: list[PlannedTurn] = []
    for agent in agents:
        own = frozen[agent.agent_id]
        peers: list[PeerMessage] = []
        if round_idx == 0:
            messages = build_initial_messages(
                question.text, dyn.prompt_version, agent.system_prompt
            )
            previous = None
            own_text = None
        else:
            neighbour_idx = in_neighbours(adjacency, agent.index)
            if dyn.peer_order == "randomized":
                derive_rng(
                    config.seed, "peer_order", question.question_id, round_idx, agent.agent_id
                ).shuffle(neighbour_idx)
            for k, j in enumerate(neighbour_idx, start=1):
                snap = frozen[by_index[j].agent_id]
                peers.append(
                    PeerMessage(
                        label=f"Peer {k}",
                        agent_id=snap.agent_id,
                        answer=snap.answer,
                        text=snap.text,
                        answer_raw=snap.answer,
                    )
                )
            messages = build_revision_messages(
                question.text,
                own.text,
                peers,
                dyn.reasoning_visibility,
                dyn.prompt_version,
                agent.system_prompt,
            )
            previous = own
            own_text = own.text
        request = InferenceRequest(
            model=agent.model,
            messages=messages,
            temperature=agent.temperature,
            top_p=agent.top_p,
            max_tokens=agent.max_tokens,
            seed=derive_seed(
                config.seed, "request", question.question_id, round_idx, agent.agent_id
            ),
            logprobs=config.inference.collect_logprobs,
        )
        plans.append(
            PlannedTurn(
                agent=agent,
                request=request,
                own_previous_text=own_text,
                peers=tuple(
                    PeerView(agent_id=p.agent_id, answer=p.answer, text=p.text) for p in peers
                ),
                previous=previous,
            )
        )
    return plans


async def _execute(
    run_id: str,
    plan: PlannedTurn,
    round_idx: int,
    question: BenchmarkItem,
    provider: InferenceProvider,
    semaphore: asyncio.Semaphore,
    on_call: OnCall | None,
) -> AgentTurn:
    agent = plan.agent
    turn = AgentTurn(
        agent_id=agent.agent_id,
        model=agent.model,
        family=agent.family,
        round=round_idx,
        messages=plan.request.messages,
        request_params=plan.request.params(),
        own_previous_text=plan.own_previous_text,
        peers_seen=list(plan.peers),
        provider=provider.name,
        previous_answer=plan.previous.answer if plan.previous else None,
        previous_correct=plan.previous.correct if plan.previous else None,
    )
    async with semaphore:
        try:
            resp = await provider.generate(plan.request)
        except InferenceError as exc:
            turn.parse_status = "error"
            turn.error = str(exc)
        else:
            ext = extract_answer(resp.text)
            turn.raw_text = resp.text
            turn.reasoning = ext.reasoning
            turn.answer = ext.answer
            turn.answer_raw = ext.answer_raw
            turn.parse_status = ext.status
            turn.input_tokens = resp.input_tokens
            turn.output_tokens = resp.output_tokens
            turn.latency_s = resp.latency_s
            turn.stop_reason = resp.stop_reason
            turn.provider_metadata = resp.raw_metadata
            turn.unsupported = resp.unsupported
            turn.logprobs = resp.logprobs
    turn.correct = answers_match(turn.answer, question.ground_truth)
    if round_idx > 0:
        turn.transition = (
            "unknown"
            if question.ground_truth is None
            else transition_label(turn.previous_correct, turn.correct)  # type: ignore[assignment]
        )
    if on_call is not None:
        result = on_call(turn)
        if asyncio.iscoroutine(result):
            await result
    return turn


async def run_round(
    *,
    run_id: str,
    round_idx: int,
    question: BenchmarkItem,
    agents: list[Agent],
    adjacency: np.ndarray,
    config: ExperimentConfig,
    provider: InferenceProvider,
    semaphore: asyncio.Semaphore,
    on_call: OnCall | None = None,
) -> list[AgentTurn]:
    """Generate (but do not commit) all agents' round-``round_idx`` responses."""
    plans = plan_round(
        round_idx=round_idx, question=question, agents=agents, adjacency=adjacency, config=config
    )
    return list(
        await asyncio.gather(
            *(
                _execute(run_id, plan, round_idx, question, provider, semaphore, on_call)
                for plan in plans
            )
        )
    )


def commit_round(agents: list[Agent], turns: list[AgentTurn]) -> None:
    """Commit all agents' new states simultaneously."""
    by_id = {t.agent_id: t for t in turns}
    for agent in agents:
        agent.commit(by_id[agent.agent_id])
