"""Ollama + vLLM through the common interface, against fake engines on real localhost sockets.

Covers: OpenAI-compatible request shape (base URL, API key, model id, sampling parameters),
JSON-schema structured output on both providers, heterogeneous endpoints, concurrency with
synchronous rounds, retry/timeout/malformed-response handling, and provenance recording.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from conftest import custom_benchmark, make_config
from fake_servers import GLOBAL, FakeServer, serve
from project_c.dynamics.prompts import RESPONSE_SCHEMA_V1, STRUCTURED_SUFFIX_V1
from project_c.evaluation.structured import extract_structured
from project_c.experiments import ExperimentRunner, create_run
from project_c.inference import InferenceError, InferenceRequest, OllamaProvider, VLLMProvider
from project_c.schemas.config import (
    DynamicsConfig,
    EndpointConfig,
    ExperimentConfig,
    InferenceConfig,
    ModelSpec,
    PopulationConfig,
)

QWEN = "Qwen/Qwen3-4B"
QUESTION = custom_benchmark(("What is 2+2?", "4"))


def one_agent(model: str = QWEN, count: int = 1, **kw) -> PopulationConfig:
    return PopulationConfig(models=[ModelSpec(id=model, count=count, **kw)])


async def run_experiment(store, **overrides):
    overrides.setdefault("benchmark", QUESTION)
    config = make_config(**overrides)
    run_id = create_run(store, config)
    try:
        status = await ExperimentRunner(store, run_id).run()
    except Exception:  # noqa: BLE001 - the runner re-raises after persisting status "failed"
        status = store.get_run(run_id)["status"]
    return run_id, status


def turns(store, run_id):
    return [t for rec in store.read_rounds(run_id) for t in rec.agents]


def events(store, run_id, type_):
    lines = (store.run_dir(run_id) / "events.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e["type"] == type_]


# --------------------------------------------------------------------------------------------
# Provider level: request shape, auth, capabilities
# --------------------------------------------------------------------------------------------
REQUEST = InferenceRequest(
    model=QWEN,
    messages=[{"role": "user", "content": "hi"}],
    temperature=0.3,
    top_p=0.9,
    max_tokens=64,
    seed=5,
    logprobs=True,
    context_length=8192,
    response_schema=RESPONSE_SCHEMA_V1,
)


async def test_vllm_request_uses_configured_url_key_model_and_parameters():
    srv = FakeServer("v", api_key="sek")
    with serve(srv) as url:
        provider = VLLMProvider(base_url=url, api_key="sek")
        resp = await provider.generate(REQUEST)
        await provider.aclose()
    body = srv.requests[0]
    assert srv.headers[0]["authorization"] == "Bearer sek"
    assert body["model"] == QWEN  # exact configured identifier, never substituted
    assert (body["temperature"], body["top_p"], body["max_tokens"], body["seed"]) == (
        0.3, 0.9, 64, 5,
    )  # fmt: skip
    assert body["logprobs"] is True
    rf = body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == RESPONSE_SCHEMA_V1
    assert rf["json_schema"]["strict"] is True
    assert resp.provider == "vllm" and resp.unsupported == []  # everything honoured


async def test_ollama_gets_same_schema_and_records_unsupported_capabilities():
    srv = FakeServer("o", kind="ollama", models=("qwen3:4b",))
    with serve(srv) as url:
        provider = OllamaProvider(base_url=url)
        resp = await provider.generate(
            REQUEST.__class__(**{**REQUEST.__dict__, "model": "qwen3:4b"})
        )
        await provider.aclose()
    body = srv.requests[0]
    assert body["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA_V1
    assert "logprobs" not in body
    assert resp.unsupported == ["logprobs", "context_length"]  # explicit, never silent


async def test_wrong_api_key_is_a_non_retryable_client_error():
    with serve(FakeServer("v", api_key="right")) as url:
        provider = VLLMProvider(base_url=url, api_key="wrong")
        with pytest.raises(InferenceError) as exc:
            await provider.generate(REQUEST)
        await provider.aclose()
    assert exc.value.kind == "client" and exc.value.retryable is False


async def test_vllm_describe_and_health_report_engine_facts():
    srv = FakeServer("v", api_key="sek", version="0.10.1", max_model_len=4096)
    with serve(srv) as url:
        provider = VLLMProvider(base_url=url, api_key="sek")  # health sends the key too
        info = await provider.describe([QWEN, "missing"])
        report = await provider.health([QWEN, "missing"])
        await provider.aclose()
    assert info["version"] == "0.10.1" and info["engine"] == "vllm"
    assert info["models"][QWEN] == {"served": True, "root": QWEN, "max_model_len": 4096}
    assert info["models"]["missing"]["served"] is False
    assert report["available"] and report["missing_models"] == ["missing"]
    assert report["generation"][QWEN]["ok"] is True


# --------------------------------------------------------------------------------------------
# Structured (JSON-schema) output through the whole experiment path
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["vllm", "ollama"])
async def test_structured_output_is_identical_on_both_providers(store, kind):
    srv = FakeServer("s", kind=kind, models=(QWEN,))
    with serve(srv) as url:
        run_id, status = await run_experiment(
            store,
            inference=InferenceConfig(provider=kind, base_url=url, structured_output=True),
            population=one_agent(),
            dynamics=DynamicsConfig(rounds=1),
        )
    assert status == "completed"
    for body in srv.requests:
        assert body["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA_V1
        assert body["messages"][0]["content"].endswith(STRUCTURED_SUFFIX_V1)
    for t in turns(store, run_id):
        assert t.parse_status == "ok" and t.answer == "4" and t.correct is True
        assert t.request_params["response_format"] == "json_schema:agent_response"
        assert "ANSWER:" in t.messages[-1]["content"] or t.round == 0
    # Round 1 peers see the previous answer in the usual form, whichever output mode was used.
    assert "ANSWER: 4" in turns(store, run_id)[-1].messages[-1]["content"]


async def test_free_text_mode_is_unchanged(store):
    srv = FakeServer("s")
    with serve(srv) as url:
        run_id, _ = await run_experiment(
            store,
            inference=InferenceConfig(provider="vllm", base_url=url),
            population=one_agent(),
            dynamics=DynamicsConfig(rounds=0),
        )
    assert "response_format" not in srv.requests[0]
    assert STRUCTURED_SUFFIX_V1 not in srv.requests[0]["messages"][0]["content"]
    (t,) = turns(store, run_id)
    assert t.answer == "4" and t.request_params["response_format"] is None


async def test_server_ignoring_the_schema_is_a_parse_failure_not_a_silent_fallback(store):
    srv = FakeServer("s", script=["no_schema"])
    with serve(srv) as url:
        run_id, _ = await run_experiment(
            store,
            inference=InferenceConfig(provider="vllm", base_url=url, structured_output=True),
            population=one_agent(),
            dynamics=DynamicsConfig(rounds=0),
        )
    (t,) = turns(store, run_id)
    assert t.parse_status == "parse_failure" and t.answer is None
    assert len(srv.requests) == 1  # an observation, not a retryable fault


async def test_structured_and_free_text_modes_agree_on_the_mock_backend(store):
    answers = {}
    for structured in (False, True):
        cfg = make_config(inference=InferenceConfig(provider="mock", structured_output=structured))
        run_id = create_run(store, cfg)
        assert await ExperimentRunner(store, run_id).run() == "completed"
        answers[structured] = [(t.agent_id, t.answer) for t in turns(store, run_id)]
    assert answers[False] == answers[True]


def test_extract_structured_cases():
    ok = extract_structured('{"reasoning": "r", "answer": "1,234.50"}')
    assert (ok.status, ok.answer, ok.answer_raw, ok.reasoning) == ("ok", "1234.5", "1,234.50", "r")
    assert (
        extract_structured('<think>x</think>```json\n{"reasoning":"r","answer":7}\n```').answer
        == "7"
    )
    assert extract_structured('{"reasoning":"r","answer":"(c)"}', "choice").answer == "C"
    for bad in ("", "not json", '["answer"]', '{"reasoning":"r"}', '{"answer":null}',
                '{"answer":true}', '{"answer":"  "}', '{"reasoning":"cut off'):  # fmt: skip
        assert extract_structured(bad).status == "parse_failure"


# --------------------------------------------------------------------------------------------
# Heterogeneous endpoints, provenance and secrets
# --------------------------------------------------------------------------------------------
async def test_heterogeneous_population_across_endpoints(store, monkeypatch):
    monkeypatch.setenv("PROJECT_C_API_KEY", "global-key")
    monkeypatch.setenv("VLLM_B_KEY", "b-key")
    a = FakeServer("ollama-a", kind="ollama", models=("qwen3:4b",), version="0.9.0")
    b = FakeServer("vllm-b", api_key="b-key", models=(QWEN,), version="0.10.1", answer="5")
    with serve(a) as url_a, serve(b) as url_b:
        run_id, status = await run_experiment(
            store,
            inference=InferenceConfig(
                provider="ollama",
                base_url=url_a,
                max_concurrency=2,
                endpoints={
                    "vllm_b": EndpointConfig(
                        provider="vllm",
                        base_url=url_b,
                        api_key_env="VLLM_B_KEY",
                        quantization="awq",
                        context_length=8192,
                    )  # fmt: skip
                },
            ),
            population=PopulationConfig(
                models=[
                    ModelSpec(id="qwen3:4b", count=2),
                    ModelSpec(id=QWEN, count=2, endpoint="vllm_b"),
                ]
            ),
            dynamics=DynamicsConfig(rounds=1),
        )
    assert status == "completed"
    assert {r["model"] for r in a.requests} == {"qwen3:4b"} and len(a.requests) == 4
    assert {r["model"] for r in b.requests} == {QWEN} and len(b.requests) == 4
    # The global key goes to the default endpoint only; the named endpoint uses its own.
    assert {h["authorization"] for h in a.headers} == {"Bearer global-key"}
    assert {h["authorization"] for h in b.headers} == {"Bearer b-key"}

    by_model = {t.model: t for t in turns(store, run_id)}
    assert (by_model["qwen3:4b"].provider, by_model["qwen3:4b"].endpoint) == ("ollama", None)
    assert (by_model[QWEN].provider, by_model[QWEN].endpoint) == ("vllm", "vllm_b")
    assert by_model[QWEN].answer == "5" and by_model["qwen3:4b"].answer == "4"

    manifest = store.read_manifest(run_id)
    eps = manifest["endpoints"]
    assert eps["default"]["version"] == "0.9.0"
    assert eps["default"]["models"]["qwen3:4b"]["details"]["quantization_level"] == "Q4_K_M"
    assert eps["vllm_b"]["version"] == "0.10.1" and eps["vllm_b"]["engine"] == "vllm"
    assert eps["vllm_b"]["models"][QWEN]["max_model_len"] == 8192
    assert eps["vllm_b"]["declared"]["quantization"] == "awq"
    assert manifest["provider_info"] == eps["default"]  # pre-existing key keeps its meaning
    assert manifest["inference"]["endpoints"]["vllm_b"]["api_key_env"] == "VLLM_B_KEY"
    assert [p["endpoint"] for p in manifest["population"]] == [None, None, "vllm_b", "vllm_b"]
    assert manifest["sessions"][0]["endpoints"].keys() == eps.keys()
    for secret in ("b-key", "global-key"):  # secrets never reach disk
        for f in store.run_dir(run_id).rglob("*.json*"):
            assert secret not in f.read_text()


async def test_unset_api_key_env_fails_the_run_instead_of_going_unauthenticated(store, monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    run_id, status = await run_experiment(
        store,
        inference=InferenceConfig(provider="vllm", base_url="http://127.0.0.1:9/v1",
                                  api_key_env="NOPE_KEY"),
        population=one_agent(),
    )  # fmt: skip
    assert status == "failed"
    assert "NOPE_KEY" in store.get_run(run_id)["error"]


def test_config_validation_and_backward_compatibility():
    with pytest.raises(ValidationError, match="unknown endpoint 'nope'"):
        make_config(population=one_agent(endpoint="nope"))
    with pytest.raises(ValidationError, match="reserved"):
        InferenceConfig(endpoints={"default": EndpointConfig(provider="vllm")})
    # A pre-existing (Ollama-era) config has none of the new fields and still validates.
    old = {
        "name": "old", "inference": {"provider": "ollama", "max_concurrency": 2},
        "population": {"models": [{"id": "qwen3:4b", "count": 2}]},
    }  # fmt: skip
    cfg = ExperimentConfig.model_validate(old)
    assert cfg.inference.max_retries == 0 and cfg.inference.structured_output is False
    assert cfg.inference.endpoints == {} and cfg.population.models[0].endpoint is None
    secret = InferenceConfig(provider="vllm", api_key="s3cret", endpoints={
        "x": EndpointConfig(provider="vllm", api_key="s4cret")})  # fmt: skip
    assert "s3cret" not in secret.model_dump_json() and "s4cret" not in secret.model_dump_json()


async def test_ollama_experiment_is_unchanged(store):
    srv = FakeServer("o", kind="ollama", models=("qwen3:4b",), version="0.9.0")
    with serve(srv) as url:
        run_id, status = await run_experiment(
            store,
            inference=InferenceConfig(provider="ollama", base_url=url, max_concurrency=2),
            population=one_agent("qwen3:4b", count=2),
            dynamics=DynamicsConfig(rounds=1),
        )
    assert status == "completed"
    t = turns(store, run_id)[0]
    assert (t.provider, t.endpoint, t.attempts, t.retry_log) == ("ollama", None, 1, [])
    assert {"temperature", "top_p", "max_tokens", "seed", "logprobs"} <= t.request_params.keys()
    assert store.read_manifest(run_id)["provider_info"]["version"] == "0.9.0"
    assert store.read_metrics(run_id)["total_calls"] == 4


# --------------------------------------------------------------------------------------------
# Concurrency with synchronous rounds
# --------------------------------------------------------------------------------------------
async def test_agents_in_a_round_run_concurrently_and_rounds_stay_synchronous(store):
    srv = FakeServer("v", delay_s=0.15)
    with serve(srv) as url:
        _, status = await run_experiment(
            store,
            inference=InferenceConfig(provider="vllm", base_url=url, max_concurrency=8),
            population=one_agent(count=4),
            dynamics=DynamicsConfig(rounds=2),
        )
    assert status == "completed"
    assert srv.peak == 4  # all four agents' calls were in flight together (continuous batching)
    assert sum(k == "start" for k, _, _ in srv.events) == 12  # 4 agents x 3 rounds
    # Synchronous rounds: the (4k+1)-th request cannot start before 4k requests have finished,
    # i.e. no call of round k+1 begins until every call of round k is done.
    starts = ends = 0
    for kind, _, _ in sorted(srv.events, key=lambda e: e[2]):
        if kind == "start":
            assert ends >= 4 * (starts // 4)
            starts += 1
        else:
            ends += 1


async def test_concurrency_limit_is_per_endpoint(store):
    GLOBAL.update(inflight=0, peak=0)
    a = FakeServer("a", delay_s=0.1, models=(QWEN,))
    b = FakeServer("b", delay_s=0.1, models=("other/model",))
    with serve(a) as url_a, serve(b) as url_b:
        _, status = await run_experiment(
            store,
            inference=InferenceConfig(
                provider="vllm",
                base_url=url_a,
                max_concurrency=2,
                endpoints={"b": EndpointConfig(provider="vllm", base_url=url_b, max_concurrency=1)},
            ),  # fmt: skip
            population=PopulationConfig(
                models=[
                    ModelSpec(id=QWEN, count=4),
                    ModelSpec(id="other/model", count=4, endpoint="b"),
                ]
            ),
            dynamics=DynamicsConfig(rounds=0),
        )
    assert status == "completed"
    assert a.peak == 2 and b.peak == 1  # each endpoint honours its own limit...
    assert GLOBAL["peak"] == 3  # ...and the endpoints are driven in parallel


# --------------------------------------------------------------------------------------------
# Failures, retries and malformed responses
# --------------------------------------------------------------------------------------------
def inference(url, **kw) -> InferenceConfig:
    return InferenceConfig(provider="vllm", base_url=url, retry_backoff_s=0, **kw)


async def run_single(store, url, **inf):
    return await run_experiment(
        store, inference=inference(url, **inf), population=one_agent(),
        dynamics=DynamicsConfig(rounds=0),
    )  # fmt: skip


async def test_transient_failures_are_retried_with_the_identical_request(store):
    srv = FakeServer("v", script=["503", "malformed"])
    with serve(srv) as url:
        run_id, status = await run_single(store, url, max_retries=2)
    assert status == "completed"
    (t,) = turns(store, run_id)
    assert t.parse_status == "ok" and t.answer == "4" and t.attempts == 3
    assert [e["kind"] for e in t.retry_log] == ["server", "malformed"]
    assert len(srv.requests) == 3 and srv.requests[0] == srv.requests[1] == srv.requests[2]
    (warning,) = events(store, run_id, "warning")
    assert warning["kind"] == "retry" and "3 attempts" in warning["message"]
    stats = store.read_manifest(run_id)["sessions"][0]["inference_stats"]
    assert stats == {"failed_calls": 0, "retried_calls": 1, "retry_attempts": 2}


async def test_timeouts_are_retried(store):
    srv = FakeServer("v", script=["slow"])
    with serve(srv) as url:
        run_id, _ = await run_single(store, url, max_retries=1, request_timeout_s=0.25)
    (t,) = turns(store, run_id)
    assert t.attempts == 2 and t.retry_log[0]["kind"] == "timeout" and t.answer == "4"


async def test_unparseable_http_body_is_handled_as_malformed(store):
    srv = FakeServer("v", script=["bad_json"])
    with serve(srv) as url:
        run_id, _ = await run_single(store, url, max_retries=1)
    (t,) = turns(store, run_id)
    assert t.attempts == 2 and t.retry_log[0]["kind"] == "malformed" and t.answer == "4"


async def test_without_retries_a_failure_is_recorded_not_masked(store):
    srv = FakeServer("v", script=["503"])
    with serve(srv) as url:
        run_id, status = await run_single(store, url)  # max_retries defaults to 0
    assert status == "completed"  # the run continues; the failure is data
    (t,) = turns(store, run_id)
    assert t.parse_status == "error" and t.answer is None and "503" in t.error
    assert t.attempts == 1 and len(srv.requests) == 1
    assert store.read_manifest(run_id)["sessions"][0]["inference_stats"]["failed_calls"] == 1
    assert any(w["kind"] == "error" for w in events(store, run_id, "warning"))


async def test_exhausted_retries_and_client_errors(store):
    srv = FakeServer("v", script=["503"] * 3)
    with serve(srv) as url:
        run_id, _ = await run_single(store, url, max_retries=2)
    (t,) = turns(store, run_id)
    assert t.parse_status == "error" and t.attempts == 3 and len(srv.requests) == 3

    srv = FakeServer("v", script=["400"])  # client errors are never retried
    with serve(srv) as url:
        run_id, _ = await run_single(store, url, max_retries=5)
    (t,) = turns(store, run_id)
    assert t.parse_status == "error" and len(srv.requests) == 1


# --------------------------------------------------------------------------------------------
# Fail-fast verification of experimental conditions
# --------------------------------------------------------------------------------------------
async def test_declared_context_larger_than_served_aborts_before_any_inference(store):
    srv = FakeServer("v", max_model_len=8192)
    with serve(srv) as url:
        run_id, status = await run_single(store, url, context_length=16384)
    assert status == "failed" and srv.requests == []
    assert "max_model_len=8192" in store.get_run(run_id)["error"]


async def test_model_not_served_aborts_before_any_inference(store):
    srv = FakeServer("v", models=("something/else",))
    with serve(srv) as url:
        run_id, status = await run_single(store, url)
    assert status == "failed" and srv.requests == []
    assert "does not serve model" in store.get_run(run_id)["error"]


async def test_context_budget_overflow_is_flagged(store):
    srv = FakeServer("v")  # reports 20 prompt tokens; default max_tokens is 1024
    with serve(srv) as url:
        run_id, _ = await run_single(store, url, context_length=512)
    (t,) = turns(store, run_id)
    assert t.provider_metadata["context_budget_exceeded"]["context_length"] == 512
    assert t.request_params["context_length"] == 512
    assert any(w["kind"] == "context_budget" for w in events(store, run_id, "warning"))


# --------------------------------------------------------------------------------------------
# API surface used by the frontend
# --------------------------------------------------------------------------------------------
def test_api_accepts_provider_selection_and_endpoint_config(tmp_path):
    from fastapi.testclient import TestClient

    from project_c.api import create_app

    srv = FakeServer("v", models=(QWEN,))
    config = {
        "name": "api",
        "inference": {
            "provider": "mock",
            "structured_output": True,
            "max_retries": 2,
            "endpoints": {"gpu": {"provider": "vllm", "base_url": "http://gpu:8000/v1"}},
        },
        "population": {
            "models": [{"id": "mock-a", "count": 1}, {"id": QWEN, "count": 2, "endpoint": "gpu"}]
        },
        "benchmark": {"name": "synthetic", "sample_size": 1},
    }
    with serve(srv) as url, TestClient(create_app(tmp_path / "results")) as client:
        preview = client.post("/experiments/validate", json=config).json()
        assert [a["endpoint"] for a in preview["agents"]] == [None, "gpu", "gpu"]
        bad = {**config, "population": {"models": [{"id": "x", "count": 1, "endpoint": "nope"}]}}
        assert client.post("/experiments/validate", json=bad).status_code == 422
        health = client.get("/health", params={"provider": "vllm", "base_url": url, "models": QWEN})
        assert health.json()["inference"]["available"] is True
        listed = client.get("/models", params={"provider": "vllm", "base_url": url}).json()
        assert listed["installed"] == [QWEN]
