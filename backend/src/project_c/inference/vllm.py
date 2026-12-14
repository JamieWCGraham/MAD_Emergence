"""vLLM provider (OpenAI-compatible server). Intended for cloud GPU runs (see docs/runpod_vllm.md)."""

from __future__ import annotations

from typing import Any

import httpx

from project_c.inference.openai_compat import OpenAICompatibleProvider


class VLLMProvider(OpenAICompatibleProvider):
    name = "vllm"
    default_base_url = "http://localhost:8000/v1"
    supports_logprobs = True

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
