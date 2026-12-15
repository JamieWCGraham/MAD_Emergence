"""Milestone 2 vLLM trio (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B) against fake vLLM servers.

One server per model, as in the manual RunPod deployment (docs/runpod_vllm.md). Verifies:
Gemma-2's missing system role, structured outputs under every condition, concurrent rounds
across endpoints, and that the shipped configurations are valid.
"""

from __future__ import annotations

import json

import pytest

from conftest import make_config
from fake_servers import GLOBAL, FakeServer, serve
from project_c.agents.registry import load_registry, resolve_system_role
from project_c.dynamics.prompts import adapt_system_role
from project_c.experiments import ExperimentRunner, create_run
from project_c.schemas.config import (
    BenchmarkConfig,
    DynamicsConfig,
    EndpointConfig,
    InferenceConfig,
    ModelSpec,
    PopulationConfig,
)

QWEN = "Qwen/Qwen2.5-7B-Instruct"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
GEMMA = "google/gemma-2-9b-it"


def trio_config(
    urls: dict[str, str], *, condition: str = "debate", rounds: int = 2, questions: int = 3, **kw
):
    ep = lambda u: EndpointConfig(provider="vllm", base_url=u, context_length=8192)  # noqa: E731
    return make_config(
        inference=InferenceConfig(
            provider="vllm",
            base_url=urls["qwen"],
            max_concurrency=8,
            structured_output=True,
            context_length=8192,
            endpoints={"llama": ep(urls["llama"]), "gemma": ep(urls["gemma"])},
        ),
        population=PopulationConfig(
            models=[
                ModelSpec(id=QWEN, count=2),
                ModelSpec(id=LLAMA, count=2, endpoint="llama"),
                ModelSpec(id=GEMMA, count=2, endpoint="gemma"),
            ]
        ),
        dynamics=DynamicsConfig(condition=condition, rounds=rounds),
        benchmark=BenchmarkConfig(name="synthetic", sample_size=questions),
        **kw,
    )


@pytest.fixture
def trio():
    qwen = FakeServer("qwen", models=(QWEN,), answer="4", delay_s=0.05)
    llama = FakeServer("llama", models=(LLAMA,), answer="4", delay_s=0.05)
    gemma = FakeServer("gemma", models=(GEMMA,), answer="4", delay_s=0.05, reject_system=True)
    GLOBAL.update(inflight=0, peak=0)
    with serve(qwen) as a, serve(llama) as b, serve(gemma) as c:
        yield {"qwen": qwen, "llama": llama, "gemma": gemma}, {"qwen": a, "llama": b, "gemma": c}


def test_registry_knows_the_trio_and_only_gemma2_merges_the_system_prompt():
    reg = load_registry()
    by_id = {e["id"]: e for e in reg}
    for model, family in ((QWEN, "qwen"), (LLAMA, "llama"), (GEMMA, "gemma")):
        assert by_id[model]["family"] == family and "vllm" in by_id[model]["providers"]
    assert resolve_system_role(QWEN, None, reg) == "native"
    assert resolve_system_role(LLAMA, None, reg) == "native"
    assert resolve_system_role(GEMMA, None, reg) == "merge_into_user"
    assert resolve_system_role(GEMMA, "native", reg) == "native"  # explicit config wins
    # Ollama's gemma2 handles the system role itself, so it is not rewritten there.
    assert resolve_system_role("gemma2:9b", None, reg) == "native"


def test_adapt_system_role_is_pure_and_idempotent():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    out = adapt_system_role(msgs, "merge_into_user")
    assert out == [{"role": "user", "content": "S\n\nU"}] and msgs[0]["role"] == "system"
    assert adapt_system_role(out, "merge_into_user") == out
    assert adapt_system_role(msgs, "native") == msgs
    with pytest.raises(ValueError):
        adapt_system_role(msgs, "other")


@pytest.mark.parametrize(
    "condition", ["debate", "private_revision", "independent_matched", "independent"]
)
async def test_trio_runs_every_condition_with_structured_output_and_gemma_without_system_role(
    store, trio, condition
):
    servers, urls = trio
    rounds = 0 if condition == "independent" else 2
    rid = create_run(store, trio_config(urls, condition=condition, rounds=rounds))
    assert await ExperimentRunner(store, rid).run() == "completed"
    n = 6 * (rounds + 1) * 3  # agents x rounds x questions
    assert sum(len(s.requests) for s in servers.values()) == n
    for s in servers.values():
        assert len(s.requests) == n // 3
        # structured output is requested identically on every endpoint, every round
        assert all(r["response_format"]["json_schema"]["strict"] is True for r in s.requests)
    assert all(m["role"] != "system" for r in servers["gemma"].requests for m in r["messages"])
    assert any(m["role"] == "system" for r in servers["qwen"].requests for m in r["messages"])
    # the transformed (not the pre-adaptation) messages are what is recorded as the inference input
    turns = [t for rec in store.read_rounds(rid) for t in rec.agents]
    gemma_turns = [t for t in turns if t.model == GEMMA]
    assert len(gemma_turns) == n // 3 and all(
        t.messages[0]["role"] == "user" and t.parse_status == "ok" for t in gemma_turns
    )
    assert all(t.messages[0]["role"] == "system" for t in turns if t.model == QWEN)
    assert {t.answer for t in turns} == {"4"}  # all structured outputs parsed
    assert store.read_manifest(rid)["endpoints"]["gemma"]["models"][GEMMA]["max_model_len"] == 8192


async def test_without_the_merge_gemma2_is_rejected_by_the_server(store, trio):
    """Guards the fix: the fake Gemma server mimics vLLM's 400 on a system message."""
    _, urls = trio
    cfg = trio_config(urls, rounds=0)
    cfg.population.models[2] = ModelSpec(id=GEMMA, count=2, endpoint="gemma", system_role="native")
    rid = create_run(store, cfg)
    await ExperimentRunner(store, rid).run()
    turns = [t for rec in store.read_rounds(rid) for t in rec.agents]
    gemma = [t for t in turns if t.model == GEMMA]
    assert gemma and all(
        t.parse_status != "ok" and t.answer is None for t in gemma
    )  # recorded, not masked
    assert all(t.parse_status == "ok" for t in turns if t.model != GEMMA)


async def test_rounds_run_concurrently_across_the_three_endpoints(store, trio):
    servers, urls = trio
    rid = create_run(store, trio_config(urls, rounds=1, questions=1))
    assert await ExperimentRunner(store, rid).run() == "completed"
    assert all(s.peak >= 2 for s in servers.values())  # both agents of a model in flight together
    assert GLOBAL["peak"] >= 4  # and the endpoints were busy at the same time
    # synchronous within a question (questions may overlap each other): no round-1 request (revision prompt) starts before every round-0 request ended
    ev = sorted((e for s in servers.values() for e in s.events), key=lambda e: e[2])
    last_r0_end = max(t for k, rev, t in ev if k == "end" and not rev)
    first_r1_start = min(t for k, rev, t in ev if k == "start" and rev)
    assert first_r1_start >= last_r0_end


async def test_private_revision_prompt_contains_only_the_agents_own_previous_answer(store, trio):
    servers, urls = trio
    for s, ans in zip(servers.values(), ("4", "5", "6"), strict=True):
        s.answer = ans
    rid = create_run(store, trio_config(urls, condition="private_revision", rounds=1))
    assert await ExperimentRunner(store, rid).run() == "completed"
    for name, ans in (("qwen", "4"), ("llama", "5"), ("gemma", "6")):
        revisions = [
            r["messages"][-1]["content"] for r in servers[name].requests
            if "Your previous response:" in r["messages"][-1]["content"]
        ]  # fmt: skip
        assert revisions and all(f"[{name}:" in c for c in revisions)
        other = {"4", "5", "6"} - {ans}
        assert all(
            f"ANSWER: {o}" not in c and f'"answer": "{o}"' not in c
            for c in revisions
            for o in other
        )


def test_vllm_example_experiments_and_suite_declare_the_trio_with_matching_context():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2] / "configs"
    doc = yaml.safe_load((root / "suites" / "vllm_mmlu_pro_hetero.yaml").read_text())
    models = {m["id"] for m in doc["base"]["population"]["models"]}
    assert models == {QWEN, LLAMA, GEMMA}
    inf = doc["base"]["inference"]
    assert inf["provider"] == "vllm" and inf["structured_output"] is True
    assert {inf["context_length"], *(e["context_length"] for e in inf["endpoints"].values())} == {
        8192
    }
    for e in inf["endpoints"].values():  # no secrets in the config, only env var names
        assert "api_key" not in e and e["api_key_env"].endswith("_KEY")
    assert json.dumps(doc).count("sk-") == 0
