"""Common inference provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class InferenceRequest:
    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = None
    logprobs: bool = False

    def params(self) -> dict[str, Any]:
        """Generation parameters (everything except the messages) for persistence."""
        d = asdict(self)
        d.pop("messages")
        return d


@dataclass
class InferenceResponse:
    text: str
    model: str
    provider: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    stop_reason: str | None
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    logprobs: Any | None = None
    # Requested capabilities the provider could not honour (never silently dropped).
    unsupported: list[str] = field(default_factory=list)


class InferenceError(RuntimeError):
    """Raised when a provider fails to produce a response."""


class InferenceProvider(ABC):
    name: str = "base"
    # Capability flags; unsupported requested features are reported on each response.
    supports_seed: bool = True
    supports_logprobs: bool = False

    @abstractmethod
    async def generate(self, request: InferenceRequest) -> InferenceResponse: ...

    @abstractmethod
    async def health(self, models: list[str] | None = None) -> dict[str, Any]:
        """Report endpoint availability, installed models and basic generation capability."""

    async def describe(self, models: list[str]) -> dict[str, Any]:
        """Best-effort provenance: provider version and model checkpoint identifiers."""
        return {"provider": self.name}

    async def aclose(self) -> None:
        return None
