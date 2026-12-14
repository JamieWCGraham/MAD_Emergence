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
from project_c.inference.vllm import VLLMProvider
from project_c.schemas.config import InferenceConfig


def make_provider(cfg: InferenceConfig) -> InferenceProvider:
    if cfg.provider == "mock":
        return MockProvider()
    cls = OllamaProvider if cfg.provider == "ollama" else VLLMProvider
    return cls(
        base_url=cfg.base_url,
        api_key=cfg.api_key or os.environ.get("PROJECT_C_API_KEY"),
        timeout_s=cfg.request_timeout_s,
    )


__all__ = [
    "InferenceError",
    "InferenceProvider",
    "InferenceRequest",
    "InferenceResponse",
    "MockProvider",
    "OllamaProvider",
    "VLLMProvider",
    "make_provider",
]
