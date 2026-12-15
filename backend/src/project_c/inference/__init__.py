from __future__ import annotations

import os

from project_c.inference.base import (
    InferenceError,
    InferenceProvider,
    InferenceRequest,
    InferenceResponse,
)
from project_c.inference.mock import MockProvider
from project_c.inference.ollama import OllamaProvider
from project_c.inference.router import DEFAULT_ENDPOINT, Endpoint, InferenceRouter, RetryPolicy
from project_c.inference.vllm import VLLMProvider
from project_c.schemas.config import InferenceConfig

GLOBAL_API_KEY_ENV = "PROJECT_C_API_KEY"


def _resolve_api_key(
    api_key: str | None, api_key_env: str | None, fallback_env: str | None
) -> str | None:
    """Explicit key > named env var (must exist) > optional fallback env var."""
    if api_key:
        return api_key
    if api_key_env:
        value = os.environ.get(api_key_env)
        if not value:
            raise ValueError(f"api_key_env '{api_key_env}' is set but the variable is empty/unset")
        return value
    return os.environ.get(fallback_env) if fallback_env else None


def _make(
    provider: str, base_url: str | None, api_key: str | None, timeout_s: float
) -> InferenceProvider:
    if provider == "mock":
        return MockProvider()
    cls = OllamaProvider if provider == "ollama" else VLLMProvider
    return cls(base_url=base_url, api_key=api_key, timeout_s=timeout_s)


def make_provider(cfg: InferenceConfig) -> InferenceProvider:
    """A single provider for the top-level endpoint (health checks, doctor, model listing)."""
    key = _resolve_api_key(cfg.api_key, cfg.api_key_env, GLOBAL_API_KEY_ENV)
    return _make(cfg.provider, cfg.base_url, key, cfg.request_timeout_s)


def make_router(
    cfg: InferenceConfig, default_provider: InferenceProvider | None = None
) -> InferenceRouter:
    """Build the router for an experiment: the default endpoint plus any named endpoints.

    ``default_provider`` (tests, custom factories) replaces the provider of the default
    endpoint; the router then does not close it. The global ``PROJECT_C_API_KEY`` is only ever
    sent to the default endpoint, never to additional endpoints (which may be other hosts).
    """
    endpoints = {
        DEFAULT_ENDPOINT: Endpoint(
            provider=default_provider or make_provider(cfg),
            max_concurrency=cfg.max_concurrency,
            context_length=cfg.context_length,
            quantization=cfg.quantization,
            owned=default_provider is None,
        )
    }
    for name, ep in cfg.endpoints.items():
        key = _resolve_api_key(ep.api_key, ep.api_key_env, None)
        endpoints[name] = Endpoint(
            provider=_make(
                ep.provider, ep.base_url, key, ep.request_timeout_s or cfg.request_timeout_s
            ),
            max_concurrency=ep.max_concurrency or cfg.max_concurrency,
            context_length=ep.context_length,
            quantization=ep.quantization,
        )
    return InferenceRouter(endpoints, RetryPolicy(cfg.max_retries, cfg.retry_backoff_s))


__all__ = [
    "DEFAULT_ENDPOINT",
    "Endpoint",
    "InferenceError",
    "InferenceProvider",
    "InferenceRequest",
    "InferenceResponse",
    "InferenceRouter",
    "MockProvider",
    "OllamaProvider",
    "RetryPolicy",
    "VLLMProvider",
    "make_provider",
    "make_router",
]
