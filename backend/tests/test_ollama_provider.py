"""OpenAI-compatible/Ollama provider against an in-process fake Ollama server."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI, Request
from openai import AsyncOpenAI

from project_c.inference import InferenceRequest, OllamaProvider

fake = FastAPI()
seen: list[dict] = []


@fake.get("/api/tags")
async def tags():
    return {"models": [{"name": "qwen3:4b", "digest": "abc", "details": {"family": "qwen3"}}]}


@fake.get("/api/version")
async def version():
    return {"version": "0.0.test"}


@fake.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    seen.append(body)
    return {
        "id": "c1", "object": "chat.completion", "created": 0, "model": body["model"],
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok\nANSWER: 3", "reasoning": "hmm"},
        }],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    }  # fmt: skip


@pytest.fixture
def provider():
    p = OllamaProvider(base_url="http://fake/v1")
    transport = httpx.ASGITransport(app=fake)
    p.client = AsyncOpenAI(
        base_url="http://fake/v1", api_key="x", http_client=httpx.AsyncClient(transport=transport)
    )
    return p


async def test_generate_records_usage_params_and_unsupported(provider):
    seen.clear()
    resp = await provider.generate(
        InferenceRequest(
            model="qwen3:4b", messages=[{"role": "user", "content": "hi"}],
            temperature=0.3, top_p=0.9, max_tokens=64, seed=5, logprobs=True,
        )
    )  # fmt: skip
    assert resp.text.endswith("ANSWER: 3") and resp.provider == "ollama"
    assert (resp.input_tokens, resp.output_tokens, resp.stop_reason) == (11, 4, "stop")
    assert resp.unsupported == ["logprobs"]  # recorded, never silently dropped
    assert resp.raw_metadata["reasoning"] == "hmm"
    sent = seen[0]
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"], sent["seed"]) == (
        0.3,
        0.9,
        64,
        5,
    )
    assert "logprobs" not in sent and sent["model"] == "qwen3:4b"  # no model substitution


async def test_health_detects_installed_and_missing_models(provider, monkeypatch):
    async def get_json(path):
        transport = httpx.ASGITransport(app=fake)
        async with httpx.AsyncClient(transport=transport, base_url="http://fake") as c:
            return (await c.get(path)).json()

    monkeypatch.setattr(provider, "_get_json", get_json)
    report = await provider.health(["qwen3:4b", "gemma3:4b"])
    assert report["available"] and report["models"] == ["qwen3:4b"]
    assert report["missing_models"] == ["gemma3:4b"]
    assert report["generation"]["qwen3:4b"]["ok"] is True
    assert report["generation_ok"] is False
    info = await provider.describe(["qwen3:4b"])
    assert info["version"] == "0.0.test" and info["models"]["qwen3:4b"]["digest"] == "abc"


async def test_health_reports_unreachable_endpoint():
    p = OllamaProvider(base_url="http://127.0.0.1:9/v1")
    report = await p.health(["qwen3:4b"])
    assert report["available"] is False and "unreachable" in report["detail"]
