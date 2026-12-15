"""Experimental conditions: debate vs independent sampling, call-matched sampling, private revision.

The controls must differ from debate in exactly one respect (what a round >= 1 prompt contains)
and must spend exactly the same number of generation calls, otherwise comparisons are confounded.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import custom_benchmark, make_config
from project_c.agents import build_population
from project_c.benchmarks import load_benchmark
from project_c.dynamics.synchronous import commit_round, plan_round, run_round
from project_c.experiments import ExperimentRunner, create_run, prepare, validate
from project_c.inference import InferenceProvider, InferenceResponse
from project_c.schemas.config import DynamicsConfig, ModelSpec, PopulationConfig, TopologyConfig
from project_c.topology import build_adjacency

CONDITIONS = ["debate", "private_revision", "independent_matched"]


def cfg_for(condition: str, rounds: int = 2, **kw):
    return make_config(
        population=PopulationConfig(models=[ModelSpec(id=f"m{i}", count=1) for i in range(4)]),
        topology=TopologyConfig(type="fully_connected"),
        dynamics=DynamicsConfig(condition=condition, rounds=rounds, **kw),
        benchmark=custom_benchmark(("What is 1+1?", "2")),
    )


class TableProvider(InferenceProvider):
    """Agent ``m<i>`` answers ``table[i][k]`` on its k-th call (= its round / sample index)."""

    name = "table"

    def __init__(self, table: dict[str, list[str]]) -> None:
        self.table = table
        self.calls: dict[str, int] = {}
        self.requests = []

    async def generate(self, request):
        k = self.calls.get(request.model, 0)
        self.calls[request.model] = k + 1
        self.requests.append(request)
        return InferenceResponse(
            text=f"reasoning [{request.model} #{k}]\nANSWER: {self.table[request.model][k]}",
            model=request.model, provider=self.name, input_tokens=10, output_tokens=5,
            latency_s=0.0, stop_reason="stop",
        )  # fmt: skip

    async def health(self, models=None):
        return {"available": True}


async def play(config, provider, rounds: int | None = None):
    item = load_benchmark(config.benchmark, config.seed)[0]
    agents = build_population(config)
    adjacency = build_adjacency(config.topology, len(agents))
    out = []
    for r in range(config.dynamics.rounds + 1 if rounds is None else rounds):
        turns = await run_round(
            run_id="t", round_idx=r, question=item, agents=agents, adjacency=adjacency,
            config=config, provider=provider,
        )  # fmt: skip
        commit_round(agents, turns)
        out.append(turns)
    return out


# ---- configuration --------------------------------------------------------------------------
def test_independent_requires_zero_rounds_and_other_conditions_do_not():
    with pytest.raises(ValidationError, match="independent_matched"):
        make_config(dynamics=DynamicsConfig(condition="independent", rounds=2))
    make_config(dynamics=DynamicsConfig(condition="independent", rounds=0))
    for c in ("debate", "private_revision", "independent_matched"):
        make_config(dynamics=DynamicsConfig(condition=c, rounds=3))
    with pytest.raises(ValidationError):
        DynamicsConfig(condition="nonsense")


def test_default_condition_is_debate_so_existing_configs_are_unchanged():
    assert DynamicsConfig().condition == "debate"
    assert make_config().dynamics.condition == "debate"


def test_every_condition_costs_the_same_number_of_calls():
    n = {c: prepare(cfg_for(c)).estimated_calls for c in CONDITIONS}
    assert len(set(n.values())) == 1 and n["debate"] == 4 * 1 * 3
    assert prepare(cfg_for("independent", rounds=0)).estimated_calls == 4  # one sample per agent


def test_validate_warns_when_topology_is_ignored_and_reports_condition():
    v = validate(cfg_for("independent_matched"))
    assert v["condition"] == "independent_matched"
    assert any("no communication" in w for w in v["warnings"])
    assert not any("no communication" in w for w in validate(cfg_for("debate"))["warnings"])
    assert any(
        "temperature=0" in w
        for w in validate(cfg_for("private_revision", temperature=0.0))["warnings"]
    )


def test_controls_run_on_the_empty_graph_but_the_configured_graph_is_recorded():
    p = prepare(cfg_for("private_revision"))
    assert p.adjacency.sum() == 0 and p.configured_adjacency.sum() == 12  # complete K4 arcs
    assert prepare(cfg_for("debate")).adjacency.sum() == 12


# ---- prompts --------------------------------------------------------------------------------
async def test_round_zero_is_identical_across_conditions():
    """Same prompts and request seeds at round 0, so conditions are paired from the start."""
    first = {}
    for c in CONDITIONS:
        cfg = cfg_for(c)
        table = {f"m{i}": ["2"] * 3 for i in range(4)}
        (turns, *_) = await play(cfg, TableProvider(table))
        first[c] = [(t.messages, t.request_params["seed"]) for t in turns]
    assert first["debate"] == first["private_revision"] == first["independent_matched"]


async def test_debate_shows_peers_private_revision_shows_only_self():
    table = {f"m{i}": [str(100 + i), str(200 + i), str(300 + i)] for i in range(4)}
    debate = await play(cfg_for("debate"), TableProvider(table))
    private = await play(cfg_for("private_revision"), TableProvider(table))
    for i in range(4):
        d, p = debate[1][i], private[1][i]
        assert len(d.peers_seen) == 3 and p.peers_seen == []
        user_d, user_p = d.messages[-1]["content"], p.messages[-1]["content"]
        assert f"ANSWER: {100 + i}" in user_d and f"ANSWER: {100 + i}" in user_p  # own response
        for j in range(4):
            if j != i:
                assert f"ANSWER: {100 + j}" in user_d  # peers visible in debate
                assert str(100 + j) not in user_p  # and never in private revision
        assert "Peer" not in user_p
        assert p.transition is not None and p.previous_answer == str(100 + i)


async def test_independent_samples_repeat_the_round_zero_prompt_with_fresh_seeds():
    cfg = cfg_for("independent_matched", rounds=2)
    table = {f"m{i}": [str(100 + i), str(200 + i), str(300 + i)] for i in range(4)}
    rounds = await play(cfg, TableProvider(table))
    for i in range(4):
        prompts = {rounds[r][i].messages[-1]["content"] for r in range(3)}
        assert len(prompts) == 1  # no memory of earlier samples, no peers
        assert "previous response" not in prompts.pop()
        seeds = [rounds[r][i].request_params["seed"] for r in range(3)]
        assert len(set(seeds)) == 3  # distinct, so the samples are genuinely independent draws
        for r in (1, 2):
            t = rounds[r][i]
            assert t.previous_answer is None and t.transition is None and t.peers_seen == []


async def test_no_peer_text_reaches_private_revision_prompts_via_plan_round():
    cfg = cfg_for("private_revision")
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]
    agents = build_population(cfg)
    adjacency = prepare(cfg).adjacency
    for a in agents:
        a.text, a.answer = f"SECRET-{a.agent_id}\nANSWER: {a.index}", str(a.index)
    for plan in plan_round(
        round_idx=1, question=item, agents=agents, adjacency=adjacency, config=cfg
    ):
        text = plan.request.messages[-1]["content"]
        others = [f"SECRET-{a.agent_id}" for a in agents if a is not plan.agent]
        assert f"SECRET-{plan.agent.agent_id}" in text
        assert not any(o in text for o in others)


# ---- end-to-end runs ------------------------------------------------------------------------
@pytest.mark.parametrize("condition", [*CONDITIONS, "independent"])
async def test_every_condition_runs_end_to_end_on_the_mock(store, condition):
    rounds = 0 if condition == "independent" else 2
    cfg = make_config(
        dynamics=DynamicsConfig(condition=condition, rounds=rounds),
    )
    run_id = create_run(store, cfg)
    assert await ExperimentRunner(store, run_id).run() == "completed"
    m = store.read_metrics(run_id)
    assert m["condition"] == condition and m["total_calls"] == 4 * 4 * (rounds + 1)
    run = store.get_run(run_id)
    assert run["condition"] == condition and run["summary"]["headline"] is not None
    pooled = condition in ("independent", "independent_matched")
    assert all((r["pooled_vote"] is not None) == pooled for r in m["rounds"])
    assert all((r["transitions"] is not None) == (condition in ("debate", "private_revision") and r["round"] > 0)
               for r in m["rounds"])  # fmt: skip
    manifest = store.read_manifest(run_id)
    assert manifest["condition"] == condition
    if condition != "debate":
        assert (
            sum(map(sum, manifest["adjacency"])) == 0
            and sum(map(sum, manifest["configured_adjacency"])) > 0
        )


async def test_pooled_vote_accuracy_matches_hand_computation(store):
    """3 agents, truth '4', 3 samples each: samples per round are [4,5,5], [4,4,4], [5,5,4].
    Pooled plurality after sample k:
      k=0 votes {4:1, 5:2}        -> 5 (wrong)
      k=1 adds [4,4,4]: {4:4, 5:2} -> 4 (correct)
      k=2 adds [5,5,4]: {4:5, 5:4} -> 4 (correct), although round 2 alone votes 5 (wrong).
    """
    cfg = make_config(
        population=PopulationConfig(models=[ModelSpec(id=f"m{i}", count=1) for i in range(3)]),
        dynamics=DynamicsConfig(condition="independent_matched", rounds=2),
        benchmark=custom_benchmark(("What is 2+2?", "4")),
    )
    table = {"m0": ["4", "4", "5"], "m1": ["5", "4", "5"], "m2": ["5", "4", "4"]}
    run_id = create_run(store, cfg)
    await ExperimentRunner(store, run_id, TableProvider(table)).run()
    m = store.read_metrics(run_id)
    pooled = [r["pooled_vote"] for r in m["rounds"]]
    assert [p["accuracy"] for p in pooled] == [0.0, 1.0, 1.0]
    assert [p["votes_per_question"] for p in pooled] == [3, 6, 9]
    assert [r["cumulative"]["calls"] for r in m["rounds"]] == [3, 6, 9]
    assert [r["cumulative"]["tokens"] for r in m["rounds"]] == [45, 90, 135]
    assert (
        m["headline"]["metric"] == "pooled_vote_accuracy" and m["final_collective_accuracy"] == 1.0
    )
    # single-sample plurality per round is a different (and here different-valued) statistic
    assert [r["collective"]["accuracy"] for r in m["rounds"]] == [0.0, 1.0, 0.0]


async def test_independent_with_zero_rounds_equals_the_collective_metric(store):
    cfg = make_config(dynamics=DynamicsConfig(condition="independent", rounds=0))
    run_id = create_run(store, cfg)
    await ExperimentRunner(store, run_id).run()
    r0 = store.read_metrics(run_id)["rounds"][0]
    assert r0["pooled_vote"]["accuracy"] == r0["collective"]["accuracy"]


async def test_conditions_share_round_zero_results_on_the_mock(store):
    """Round 0 trajectories are bit-identical across conditions at equal seed and questions."""
    answers = {}
    for c in CONDITIONS:
        run_id = create_run(store, make_config(dynamics=DynamicsConfig(condition=c, rounds=2)))
        await ExperimentRunner(store, run_id).run()
        answers[c] = [
            [(t.agent_id, t.answer) for t in rec.agents]
            for rec in store.read_rounds(run_id)
            if rec.round == 0
        ]
    assert answers["debate"] == answers["private_revision"] == answers["independent_matched"]
