"""Shared implementation for OpenAI-compatible chat endpoints (Ollama, vLLM)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

from project_c.inference.base import (
    InferenceError,
    InferenceProvider,
    InferenceRequest,
    InferenceResponse,
)


class OpenAICompatibleProvider(InferenceProvider):
    name = "openai_compatible"
    default_base_url = "http://localhost:8000/v1"
    default_api_key = "not-needed"
    supports_seed = True
    supports_logprobs = False

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 600.0,
    ) -> None:
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout_s = timeout_s
        # max_retries=0: a failed call is recorded as a failure, never silently retried.
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key or self.default_api_key,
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

        start = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except openai.OpenAIError as exc:
            raise InferenceError(f"{self.name} request failed: {exc}") from exc
        latency = time.perf_counter() - start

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
        async with httpx.AsyncClient(timeout=5.0) as http:
            r = await http.get(f"{self.root_url}{path}")
            r.raise_for_status()
            return r.json()

    async def aclose(self) -> None:
        await self.client.close()
