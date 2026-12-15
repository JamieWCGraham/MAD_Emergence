"""In-process fake vLLM / Ollama servers on real localhost sockets (no models required).

``FakeServer`` speaks just enough of each engine's HTTP API for the engine under test:

* vLLM:   ``/v1/chat/completions``, ``/v1/models`` (with ``max_model_len``), ``/version``
          and optional Bearer-token authentication on ``/v1/*`` (``--api-key``).
* Ollama: ``/v1/chat/completions``, ``/api/tags``, ``/api/version``.

Replies are deterministic. With ``response_format`` the reply is schema-shaped JSON, otherwise
free text ending in ``ANSWER: <answer>``. A ``script`` of per-request behaviours can inject
failures (``"503"``, ``"400"``, ``"malformed"``, ``"slow"``, ``"bad_json"``), and the server
records every request, timing and the peak number of in-flight requests.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

# Shared across servers so tests can observe cross-endpoint concurrency.
GLOBAL = {"inflight": 0, "peak": 0}


@dataclass
class FakeServer:
    name: str
    kind: str = "vllm"  # "vllm" | "ollama"
    answer: str = "4"
    api_key: str | None = None
    delay_s: float = 0.0
    max_model_len: int = 8192
    reject_system: bool = False  # Gemma-2's chat template raises on a system message (HTTP 400)
    version: str = "0.0.fake"
    models: tuple[str, ...] = ("Qwen/Qwen3-4B",)
    script: list[str] = field(default_factory=list)  # consumed one entry per chat request
    # observations
    requests: list[dict[str, Any]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    events: list[tuple[str, bool, float]] = field(default_factory=list)  # (start|end, revision, t)
    inflight: int = 0
    peak: int = 0
    base_url: str = ""

    def app(self) -> FastAPI:
        app = FastAPI()
        srv = self

        def unauthorized(request: Request) -> bool:
            return srv.api_key is not None and (
                request.headers.get("authorization") != f"Bearer {srv.api_key}"
            )

        @app.get("/version")
        async def version() -> dict[str, str]:
            return {"version": srv.version}

        @app.get("/v1/models")
        async def v1_models(request: Request) -> Response:
            if unauthorized(request):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            data = [
                {"id": m, "object": "model", "root": m, "max_model_len": srv.max_model_len}
                for m in srv.models
            ]
            return JSONResponse({"object": "list", "data": data})

        @app.get("/api/version")
        async def api_version() -> dict[str, str]:
            return {"version": srv.version}

        @app.get("/api/tags")
        async def api_tags() -> dict[str, Any]:
            return {
                "models": [
                    {
                        "name": m,
                        "digest": f"sha-{m}",
                        "details": {"family": "fake", "quantization_level": "Q4_K_M"},
                    }
                    for m in srv.models
                ]
            }

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> Response:
            body = await request.json()
            if unauthorized(request):
                return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
            srv.requests.append(body)
            if srv.reject_system and any(m["role"] == "system" for m in body["messages"]):
                return JSONResponse(
                    {"error": {"message": "System role not supported"}}, status_code=400
                )
            srv.headers.append(dict(request.headers))
            revision = "Your previous response:" in body["messages"][-1]["content"]
            action = srv.script.pop(0) if srv.script else "ok"
            srv.inflight += 1
            GLOBAL["inflight"] += 1
            srv.peak = max(srv.peak, srv.inflight)
            GLOBAL["peak"] = max(GLOBAL["peak"], GLOBAL["inflight"])
            srv.events.append(("start", revision, time.perf_counter()))
            try:
                await asyncio.sleep(0.6 if action == "slow" else srv.delay_s)
                if action == "503":
                    return JSONResponse({"error": {"message": "overloaded"}}, status_code=503)
                if action == "400":
                    return JSONResponse({"error": {"message": "bad request"}}, status_code=400)
                if action == "malformed":
                    return JSONResponse({"id": "x", "object": "chat.completion", "created": 0,
                                         "model": body["model"], "choices": []})  # fmt: skip
                if action == "bad_json":
                    return Response("<html>gateway</html>", media_type="application/json")
                return JSONResponse(srv.reply(body, action))
            finally:
                srv.inflight -= 1
                GLOBAL["inflight"] -= 1
                srv.events.append(("end", revision, time.perf_counter()))

        return app

    def reply(self, body: dict[str, Any], action: str) -> dict[str, Any]:
        tag = f"[{self.name}:{body['model']}]"
        if action == "no_schema":  # ignores response_format (e.g. an old server)
            content = f"{tag} plain text\nANSWER: {self.answer}"
        elif body.get("response_format"):
            content = json.dumps({"reasoning": f"{tag} reasoning", "answer": self.answer})
        else:
            content = f"{tag} reasoning\nANSWER: {self.answer}"
        return {
            "id": f"{self.name}-{len(self.requests)}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        }  # fmt: skip


@contextmanager
def serve(server: FastAPI | FakeServer) -> Iterator[str]:
    """Run an app on an ephemeral localhost port; yields its ``http://.../v1`` base URL."""
    fake = server if isinstance(server, FakeServer) else None
    app = fake.app() if fake else server
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not uv.started:
        if time.time() > deadline:
            raise RuntimeError("fake server did not start")
        time.sleep(0.01)
    port = uv.servers[0].sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    if fake:
        fake.base_url = url
    try:
        yield url
    finally:
        uv.should_exit = True
        thread.join(timeout=10)
