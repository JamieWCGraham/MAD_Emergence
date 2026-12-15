"""Common inference provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

# Name of the JSON schema used for structured output (recorded in request params).
RESPONSE_SCHEMA_NAME = "agent_response"


@dataclass(frozen=True)
class InferenceRequest:
    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = None
    logprobs: bool = False
    # Expected context window (tokens). Providers cannot set it per request; it is verified /
    # recorded, never silently ignored (see ``InferenceResponse.unsupported``).
    context_length: int | None = None
    # JSON schema the response must satisfy (provider-side constrained decoding), or None.
    response_schema: dict[str, Any] | None = None
    # Name of the endpoint that serves this model (routing only; not a sampling parameter).
    endpoint: str | None = None

    def params(self) -> dict[str, Any]:
        """Generation parameters (everything except the messages) for persistence."""
        d = asdict(self)
        d.pop("messages")
        d.pop("endpoint")
        schema = d.pop("response_schema")
        d["response_format"] = f"json_schema:{RESPONSE_SCHEMA_NAME}" if schema else None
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
    # Failed attempts that preceded this response (set by the router; empty = first try worked).
    retry_log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def attempts(self) -> int:
        return len(self.retry_log) + 1


class InferenceError(RuntimeError):
    """Raised when a provider fails to produce a response.

    ``retryable`` marks transient failures (timeouts, connection errors, 429/5xx, malformed
    envelopes). Client errors (bad request, auth, unknown model) are never retried.
    """

    def __init__(self, message: str, *, retryable: bool = False, kind: str = "error") -> None:
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind  # timeout | connection | rate_limit | server | malformed | client | error
        # Filled in by the router: one entry per failed attempt.
        self.attempt_log: list[dict[str, Any]] = []


class InferenceProvider(ABC):
    name: str = "base"
    # Capability flags; unsupported requested features are reported on each response.
    supports_seed: bool = True
    supports_logprobs: bool = False
    supports_json_schema: bool = True
    supports_context_length: bool = False

    @abstractmethod
    async def generate(self, request: InferenceRequest) -> InferenceResponse: ...

    @abstractmethod
    async def health(self, models: list[str] | None = None) -> dict[str, Any]:
        """Report endpoint availability, installed models and basic generation capability."""

    async def describe(self, models: list[str]) -> dict[str, Any]:
        """Best-effort provenance: provider version and model checkpoint identifiers."""
        return {"provider": self.name}

    def provider_name(self, request: InferenceRequest) -> str:
        """Name of the provider that will serve ``request`` (routers delegate to an endpoint)."""
        return self.name

    async def aclose(self) -> None:
        return None
