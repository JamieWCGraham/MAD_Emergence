"""Shared implementation for OpenAI-compatible chat endpoints (Ollama, vLLM)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

from project_c.inference.base import (
    RESPONSE_SCHEMA_NAME,
    InferenceError,
    InferenceProvider,
    InferenceRequest,
    InferenceResponse,
)


def classify_error(exc: Exception, provider: str) -> InferenceError:
    """Map an SDK/transport exception to an :class:`InferenceError` (retryable or not)."""
    msg = f"{provider} request failed: {exc}"
    if isinstance(exc, openai.APITimeoutError):
        return InferenceError(msg, retryable=True, kind="timeout")
    if isinstance(exc, openai.APIConnectionError):
        return InferenceError(msg, retryable=True, kind="connection")
    if isinstance(exc, openai.RateLimitError):
        return InferenceError(msg, retryable=True, kind="rate_limit")
    if isinstance(exc, openai.APIStatusError):
        server = exc.status_code >= 500 or exc.status_code in (408, 409)
        return InferenceError(msg, retryable=server, kind="server" if server else "client")
    # Undecodable / schema-violating response bodies.
    return InferenceError(msg, retryable=True, kind="malformed")


class OpenAICompatibleProvider(InferenceProvider):
    name = "openai_compatible"
    default_base_url = "http://localhost:8000/v1"
    default_api_key = "not-needed"
    supports_seed = True
    supports_logprobs = False
    supports_json_schema = True
    supports_context_length = False

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 600.0,
    ) -> None:
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout_s = timeout_s
        self.api_key = api_key or self.default_api_key
        # max_retries=0: retries are an explicit, logged policy of the InferenceRouter, never
        # hidden inside the SDK.
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout_s,
            max_retries=0,
        )

    @property
    def root_url(self) -> str:
        return self.base_url.removesuffix("/v1")

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        unsupported: list[str] = []
        if request.seed is not None:
            if self.supports_seed:
                kwargs["seed"] = request.seed
            else:
                unsupported.append("seed")
        if request.logprobs:
            if self.supports_logprobs:
                kwargs["logprobs"] = True
            else:
                unsupported.append("logprobs")

        if request.response_schema is not None:
            if self.supports_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": RESPONSE_SCHEMA_NAME,
                        "schema": request.response_schema,
                        "strict": True,
                    },
                }
            else:
                unsupported.append("response_schema")
        if request.context_length is not None and not self.supports_context_length:
            unsupported.append("context_length")

        start = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except (openai.OpenAIError, httpx.HTTPError, ValueError) as exc:  # ValueError: bad JSON
            raise classify_error(exc, self.name) from exc
        latency = time.perf_counter() - start

        if not resp.choices or resp.choices[0].message is None:
            raise InferenceError(
                f"{self.name} returned a malformed response (no choices/message)",
                retryable=True,
                kind="malformed",
            )
        choice = resp.choices[0]
        message = choice.message
        extras = getattr(message, "model_extra", None) or {}
        reasoning = extras.get("reasoning") or extras.get("reasoning_content")
        meta: dict[str, Any] = {
            "id": resp.id,
            "served_model": resp.model,
            "system_fingerprint": resp.system_fingerprint,
        }
        if reasoning:
            meta["reasoning"] = reasoning
        usage = resp.usage
        logprobs = None
        if request.logprobs and self.supports_logprobs and choice.logprobs is not None:
            logprobs = choice.logprobs.model_dump()
        return InferenceResponse(
            text=message.content or "",
            model=request.model,
            provider=self.name,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            latency_s=latency,
            stop_reason=choice.finish_reason,
            raw_metadata=meta,
            logprobs=logprobs,
            unsupported=unsupported,
        )

    async def _generation_probe(self, model: str) -> tuple[bool, str]:
        try:
            resp = await self.generate(
                InferenceRequest(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with the single word: ok"}],
                    temperature=0.0,
                    max_tokens=32,
                    seed=0,
                )
            )
        except InferenceError as exc:
            return False, str(exc)
        return True, f"{resp.latency_s:.2f}s, {resp.output_tokens} output tokens"

    async def _get_json(self, path: str) -> Any:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(timeout=5.0, headers=headers) as http:
            r = await http.get(f"{self.root_url}{path}")
            r.raise_for_status()
            return r.json()

    async def aclose(self) -> None:
        await self.client.close()
