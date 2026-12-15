"""vLLM provider (OpenAI-compatible server). Intended for cloud GPU runs (see docs/runpod_vllm.md)."""

from __future__ import annotations

from typing import Any

import httpx

from project_c.inference.openai_compat import OpenAICompatibleProvider


class VLLMProvider(OpenAICompatibleProvider):
    name = "vllm"
    default_base_url = "http://localhost:8000/v1"
    supports_logprobs = True
    # The context window is fixed at server start (``--max-model-len``); it cannot be set per
    # request, but ``describe`` reports it so the runner can verify the declared value.
    supports_context_length = True

    async def describe(self, models: list[str]) -> dict[str, Any]:
        """Engine version and, per model, the served checkpoint and ``max_model_len``."""
        info: dict[str, Any] = {"provider": self.name, "engine": "vllm", "base_url": self.base_url}
        try:
            info["version"] = (await self._get_json("/version")).get("version")
        except (httpx.HTTPError, ValueError) as exc:
            info["version_error"] = str(exc)
        try:
            served = {m["id"]: m for m in (await self._get_json("/v1/models")).get("data", [])}
            info["models"] = {
                m: {
                    "served": m in served,
                    "root": served.get(m, {}).get("root"),
                    "max_model_len": served.get(m, {}).get("max_model_len"),
                }
                for m in models
            }
        except (httpx.HTTPError, ValueError) as exc:
            info["describe_error"] = str(exc)
        return info

    async def health(self, models: list[str] | None = None) -> dict[str, Any]:
        report: dict[str, Any] = {
            "provider": self.name,
            "base_url": self.base_url,
            "available": False,
            "models": [],
            "missing_models": [],
            "generation": {},
        }
        try:
            served = [m["id"] for m in (await self._get_json("/v1/models")).get("data", [])]
        except (httpx.HTTPError, ValueError) as exc:
            report["detail"] = f"vLLM endpoint unreachable at {self.base_url}: {exc!s}"
            return report
        report["available"] = True
        report["models"] = served
        wanted = models or []
        report["missing_models"] = [m for m in wanted if m not in served]
        for model in wanted:
            if model in served:
                ok, detail = await self._generation_probe(model)
                report["generation"][model] = {"ok": ok, "detail": detail}
        report["generation_ok"] = (
            bool(wanted)
            and all(g["ok"] for g in report["generation"].values())
            and not report["missing_models"]
        )
        return report
