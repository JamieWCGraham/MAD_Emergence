"""Endpoint routing, per-endpoint concurrency limits and an explicit retry policy.

The router is itself an :class:`InferenceProvider`, so the dynamics engine stays unaware of how
many inference servers exist. It adds exactly three behaviours:

* **Routing** – ``request.endpoint`` selects the server (heterogeneous populations).
* **Concurrency** – an in-flight limit *per endpoint*, so a vLLM server (continuous batching)
  can be saturated while a slow local Ollama model is throttled independently.
* **Retries** – transient failures (timeouts, connection errors, 429/5xx, malformed envelopes)
  are re-sent *identically* (same messages, seed and sampling parameters) up to
  ``max_retries`` times with exponential backoff. Nothing about the request is ever altered
  to make a retry succeed; every failed attempt is logged and returned in ``retry_log`` so it
  is persisted with the turn. Client errors (4xx) and parse failures are never retried.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from project_c.inference.base import (
    InferenceError,
    InferenceProvider,
    InferenceRequest,
    InferenceResponse,
)

log = logging.getLogger("project_c.inference")

DEFAULT_ENDPOINT = "default"


@dataclass
class Endpoint:
    provider: InferenceProvider
    max_concurrency: int = 1
    context_length: int | None = None  # declared; verified by the runner where possible
    quantization: str | None = None  # declared
    owned: bool = True  # close the provider with the router
    semaphore: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.max_concurrency)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 0
    backoff_s: float = 1.0


class InferenceRouter(InferenceProvider):
    name = "router"

    def __init__(
        self,
        endpoints: dict[str, Endpoint],
        retry: RetryPolicy | None = None,
        default: str = DEFAULT_ENDPOINT,
    ) -> None:
        if default not in endpoints:
            raise ValueError(f"default endpoint '{default}' is not defined")
        self.endpoints = endpoints
        self.retry = retry or RetryPolicy()
        self.default = default

    # -- routing ----------------------------------------------------------------------------
    def _endpoint(self, request: InferenceRequest) -> tuple[str, Endpoint]:
        name = request.endpoint or self.default
        try:
            return name, self.endpoints[name]
        except KeyError:
            raise InferenceError(f"unknown inference endpoint '{name}'", kind="client") from None

    def provider_name(self, request: InferenceRequest) -> str:
        """Provider (``ollama``/``vllm``/...) that will serve ``request``."""
        _, ep = self._endpoint(request)
        return ep.provider.name

    # -- generation -------------------------------------------------------------------------
    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        name, ep = self._endpoint(request)
        retry_log: list[dict[str, Any]] = []
        for attempt in range(1, self.retry.max_retries + 2):
            async with ep.semaphore:  # released while backing off
                try:
                    resp = await ep.provider.generate(request)
                except InferenceError as exc:
                    entry = {"attempt": attempt, "kind": exc.kind, "error": str(exc)}
                    retry_log.append(entry)
                    will_retry = exc.retryable and attempt <= self.retry.max_retries
                    log.warning(
                        "inference attempt %d failed on endpoint=%s model=%s (%s)%s: %s",
                        attempt, name, request.model, exc.kind,
                        "; retrying" if will_retry else "; giving up", exc,
                    )  # fmt: skip
                    if not will_retry:
                        exc.attempt_log = retry_log
                        raise
                else:
                    resp.retry_log = retry_log
                    self._flag_context_budget(request, resp)
                    return resp
            await asyncio.sleep(self.retry.backoff_s * 2 ** (attempt - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _flag_context_budget(request: InferenceRequest, resp: InferenceResponse) -> None:
        """Flag turns whose prompt plus generation budget exceeds the declared context window
        (the engine may have truncated the prompt; the experimental condition is then suspect)."""
        ctx = request.context_length
        if ctx is not None and resp.input_tokens is not None:
            if resp.input_tokens + request.max_tokens > ctx:
                resp.raw_metadata["context_budget_exceeded"] = {
                    "context_length": ctx,
                    "input_tokens": resp.input_tokens,
                    "max_tokens": request.max_tokens,
                }

    # -- introspection ----------------------------------------------------------------------
    async def health(self, models: list[str] | None = None) -> dict[str, Any]:
        return await self.endpoints[self.default].provider.health(models)

    async def health_all(self, models_by_endpoint: dict[str, list[str]]) -> dict[str, Any]:
        names = list(models_by_endpoint)
        reports = await asyncio.gather(
            *(self.endpoints[n].provider.health(models_by_endpoint[n]) for n in names)
        )
        return dict(zip(names, reports, strict=True))

    async def describe(self, models: list[str]) -> dict[str, Any]:
        return (await self.describe_all({self.default: models}))[self.default]

    async def describe_all(self, models_by_endpoint: dict[str, list[str]]) -> dict[str, Any]:
        """Per-endpoint provenance: engine-reported facts plus the *declared* settings."""
        names = list(models_by_endpoint)
        infos = await asyncio.gather(
            *(self.endpoints[n].provider.describe(models_by_endpoint[n]) for n in names)
        )
        out: dict[str, Any] = {}
        for n, info in zip(names, infos, strict=True):
            ep = self.endpoints[n]
            out[n] = {
                **info,
                "declared": {
                    "context_length": ep.context_length,
                    "quantization": ep.quantization,
                    "max_concurrency": ep.max_concurrency,
                },
            }
        return out

    async def aclose(self) -> None:
        for ep in self.endpoints.values():
            if ep.owned:
                await ep.provider.aclose()
