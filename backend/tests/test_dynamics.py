"""Synchronous update correctness, prompt construction and leakage guarantees."""

from __future__ import annotations

import asyncio
import re
from collections import Counter

import pytest

from conftest import custom_benchmark, make_config
from project_c.agents import build_population
from project_c.benchmarks import load_benchmark
from project_c.dynamics.prompts import (
    PeerMessage,
    build_initial_messages,
    build_revision_messages,
    default_system_prompt,
)
from project_c.dynamics.synchronous import commit_round, plan_round, run_round
from project_c.inference import InferenceProvider, InferenceRequest, InferenceResponse, MockProvider
from project_c.schemas.config import DynamicsConfig, ModelSpec, PopulationConfig, TopologyConfig
from project_c.topology import build_adjacency


class MarkerProvider(InferenceProvider):
    """Replies ``MARK[<model>|r<k>]`` where k counts that model's calls (= round index).

    Random delays shuffle completion order to expose any dependence on scheduling.
    """

    name = "marker"

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.requests: list[tuple[str, int, InferenceRequest]] = []

    async def generate(self, request):
        k = self.calls[request.model]
        self.calls[request.model] += 1
        self.requests.append((request.model, k, request))
        await asyncio.sleep(0.001 * ((hash(request.model) + k) % 7))
        return InferenceResponse(
            text=f"MARK[{request.model}|r{k}]\nANSWER: {k}",
            model=request.model, provider=self.name, input_tokens=1, output_tokens=1,
            latency_s=0.0, stop_reason="stop",
        )  # fmt: skip

    async def health(self, models=None):
        return {"available": True}


def _four_distinct_models(**kw):
    return make_config(
        population=PopulationConfig(models=[ModelSpec(id=f"m{i}", count=1) for i in range(4)]),
        topology=TopologyConfig(type="ring"),
        dynamics=DynamicsConfig(rounds=3, **kw),
        benchmark=custom_benchmark(("What is 1+1?", "2")),
    )


async def _run_all_rounds(cfg, provider):
    agents = build_population(cfg)
    A = build_adjacency(cfg.topology, len(agents))
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]
    sem = asyncio.Semaphore(cfg.inference.max_concurrency)
    for r in range(cfg.dynamics.rounds + 1):
        turns = await run_round(
            run_id="t", round_idx=r, question=item, agents=agents, adjacency=A,
            config=cfg, provider=provider, semaphore=sem,
        )  # fmt: skip
        commit_round(agents, turns)
    return agents, A


async def test_no_current_round_response_leaks_into_synchronous_update():
    cfg = _four_distinct_models()
    provider = MarkerProvider()
    _, A = await _run_all_rounds(cfg, provider)
    ring_neighbours = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {0, 2}}
    for model, k, req in provider.requests:
        i = int(model[1:])
        text = req.messages[-1]["content"]
        seen = {(int(m), int(r)) for m, r in re.findall(r"MARK\[m(\d)\|r(\d+)\]", text)}
        if k == 0:
            assert seen == set()  # initial answers are independent
        else:
            # exactly own + neighbours, all from the immediately preceding round
            assert seen == {(j, k - 1) for j in ring_neighbours[i] | {i}}


async def test_peers_not_in_neighbourhood_are_never_shown():
    cfg = _four_distinct_models()
    provider = MarkerProvider()
    await _run_all_rounds(cfg, provider)
    for model, k, req in provider.requests:
        if model == "m0" and k > 0:
            assert "MARK[m2|" not in req.messages[-1]["content"]


async def test_ground_truth_never_reaches_inference_requests():
    secret = "98765.4321"
    cfg = make_config(
        benchmark=custom_benchmark(("Sum the numbers 2 and 3.", secret)),
        dynamics=DynamicsConfig(rounds=2),
    )
    provider = MarkerProvider()
    cfg = cfg.model_copy(
        update={"population": PopulationConfig(models=[ModelSpec(id="m0", count=4)])}
    )
    await _run_all_rounds(cfg, provider)
    assert provider.requests
    for _, _, req in provider.requests:
        assert "98765" not in " ".join(m["content"] for m in req.messages)


def test_plan_round_uses_only_frozen_state():
    cfg = _four_distinct_models()
    agents = build_population(cfg)
    A = build_adjacency(cfg.topology, 4)
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]
    for a in agents:  # simulate committed round-0 state
        a.answer, a.text, a.reasoning = "1", f"MARK[{a.model}|r0]\nANSWER: 1", f"MARK[{a.model}|r0]"
    plans = plan_round(round_idx=1, question=item, agents=agents, adjacency=A, config=cfg)
    for a in agents:  # mutating live agents afterwards cannot alter already-built prompts
        a.text = "MUTATED"
    assert all("MUTATED" not in p.request.messages[-1]["content"] for p in plans)


def test_randomized_peer_order_is_reproducible_and_fixed_order_is_ascending():
    cfg = make_config(
        population=PopulationConfig(models=[ModelSpec(id="mock-a", count=6)]),
        topology=TopologyConfig(type="fully_connected"),
        dynamics=DynamicsConfig(rounds=1, peer_order="randomized"),
        benchmark=custom_benchmark(("Q?", None)),
    )
    agents = build_population(cfg)
    for a in agents:
        a.answer, a.text = "1", f"ANSWER: 1 from {a.agent_id}"
    A = build_adjacency(cfg.topology, 6)
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]

    def order(c):
        plan = plan_round(round_idx=1, question=item, agents=agents, adjacency=A, config=c)
        return [p.agent_id for p in plan[0].peers]

    assert order(cfg) == order(cfg)
    assert order(cfg) != ["a1", "a2", "a3", "a4", "a5"] or order(
        cfg.model_copy(update={"seed": 99})
    ) != ["a1", "a2", "a3", "a4", "a5"]
    fixed = cfg.model_copy(update={"dynamics": DynamicsConfig(rounds=1, peer_order="fixed")})
    assert order(fixed) == ["a1", "a2", "a3", "a4", "a5"]


def test_population_construction_order_and_families():
    cfg = make_config(
        population=PopulationConfig(
            models=[ModelSpec(id="qwen3:4b", count=2), ModelSpec(id="gemma3:4b", count=1)]
        )
    )
    agents = build_population(cfg)
    assert [a.agent_id for a in agents] == ["a0", "a1", "a2"]
    assert [a.family for a in agents] == ["qwen", "qwen", "gemma"]
    assert agents[0].model == agents[1].model  # shared weights, separate state
    agents[0].answer = "x"
    assert agents[1].answer is None


def test_prompt_construction():
    msgs = build_initial_messages("What is 2+2?")
    assert msgs[0]["role"] == "system" and "ANSWER:" in msgs[0]["content"]
    assert "What is 2+2?" in msgs[1]["content"]

    peers = [
        PeerMessage("Peer 1", "a1", "5", "I think five.\nANSWER: 5", "5"),
        PeerMessage("Peer 2", "a2", "4", "Four.\nANSWER: 4", "4"),
    ]
    full = build_revision_messages("Q?", "mine\nANSWER: 4", peers)[1]["content"]
    assert "Your previous response:\nmine" in full
    assert "[Peer 1]\nI think five." in full and "[Peer 2]" in full
    assert "a1" not in full  # peers are anonymous

    short = build_revision_messages("Q?", "mine", peers, "answer_only")[1]["content"]
    assert "I think five" not in short and "ANSWER: 5" in short
    assert "no responses from peers" in build_revision_messages("Q?", "mine", [])[1]["content"]
    with pytest.raises(ValueError):
        build_initial_messages("Q?", version="v999")


def test_system_prompt_precedence_group_over_global_over_default():
    default = default_system_prompt()
    cfg = make_config(
        population=PopulationConfig(
            models=[
                ModelSpec(id="mock-a", count=2, system_prompt="  You are a skeptic. ANSWER: x  "),
                ModelSpec(id="mock-a", count=1),
                ModelSpec(id="mock-b", count=1, system_prompt="   "),  # blank = unset
            ]
        ),
        dynamics=DynamicsConfig(rounds=1, system_prompt="Global prompt. ANSWER: x"),
    )
    agents = build_population(cfg)
    assert [a.system_prompt for a in agents] == [
        "You are a skeptic. ANSWER: x",
        "You are a skeptic. ANSWER: x",
        "Global prompt. ANSWER: x",
        "Global prompt. ANSWER: x",
    ]
    no_global = cfg.model_copy(update={"dynamics": DynamicsConfig(rounds=1)})
    assert [a.system_prompt for a in build_population(no_global)][2:] == [default, default]


def test_each_agents_requests_carry_their_own_system_prompt():
    cfg = make_config(
        population=PopulationConfig(
            models=[
                ModelSpec(id="m0", count=1, system_prompt="Persona A. ANSWER: x"),
                ModelSpec(id="m1", count=1, system_prompt="Persona B. ANSWER: x"),
                ModelSpec(id="m2", count=2),
            ]
        ),
        topology=TopologyConfig(type="fully_connected"),
        dynamics=DynamicsConfig(rounds=1),
        benchmark=custom_benchmark(("Q?", None)),
    )
    agents = build_population(cfg)
    A = build_adjacency(cfg.topology, len(agents))
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]
    for a in agents:
        a.answer, a.text = "1", "ANSWER: 1"
    for round_idx in (0, 1):  # initial and revision prompts both use the agent's prompt
        plans = plan_round(
            round_idx=round_idx, question=item, agents=agents, adjacency=A, config=cfg
        )
        systems = [p.request.messages[0] for p in plans]
        assert all(m["role"] == "system" for m in systems)
        assert [m["content"] for m in systems] == [
            "Persona A. ANSWER: x",
            "Persona B. ANSWER: x",
            default_system_prompt(),
            default_system_prompt(),
        ]


def test_prompt_builders_accept_custom_system_prompt():
    assert build_initial_messages("Q?", system_prompt="Custom")[0]["content"] == "Custom"
    assert (
        build_revision_messages("Q?", "mine", [], system_prompt="Custom")[0]["content"] == "Custom"
    )
    assert build_initial_messages("Q?", system_prompt=None)[0]["content"] == default_system_prompt()
    assert build_initial_messages("Q?", system_prompt=" ")[0]["content"] == default_system_prompt()


async def test_mock_provider_is_deterministic():
    p = MockProvider()
    req = InferenceRequest(
        model="mock-a",
        messages=[{"role": "user", "content": "Question:\nCompute `6*7`.\n\nSolve."}],
        seed=1,
    )
    a, b = await p.generate(req), await p.generate(req)
    assert a.text == b.text
