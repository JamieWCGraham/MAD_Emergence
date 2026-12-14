"""Ollama provider (OpenAI-compatible endpoint at ``/v1``)."""

from __future__ import annotations

from typing import Any

import httpx

from project_c.inference.openai_compat import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    name = "ollama"
    default_base_url = "http://localhost:11434/v1"
    # Ollama's OpenAI-compatible endpoint does not return token log probabilities.
    supports_logprobs = False

    async def _installed(self) -> list[dict[str, Any]]:
        return (await self._get_json("/api/tags")).get("models", [])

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
            installed = await self._installed()
        except (httpx.HTTPError, ValueError) as exc:
            report["detail"] = f"Ollama endpoint unreachable at {self.root_url}: {exc!s}"
            return report
        report["available"] = True
        names = [m["name"] for m in installed]
        report["models"] = names

        def present(model: str) -> bool:
            return model in names or (":" not in model and f"{model}:latest" in names)

        wanted = models or []
        report["missing_models"] = [m for m in wanted if not present(m)]
        for model in wanted:
            if present(model):
                ok, detail = await self._generation_probe(model)
                report["generation"][model] = {"ok": ok, "detail": detail}
        report["generation_ok"] = (
            bool(wanted)
            and all(g["ok"] for g in report["generation"].values())
            and not report["missing_models"]
        )
        return report

    async def describe(self, models: list[str]) -> dict[str, Any]:
        info: dict[str, Any] = {"provider": self.name, "base_url": self.base_url}
        try:
            info["version"] = (await self._get_json("/api/version")).get("version")
            installed = {m["name"]: m for m in await self._installed()}
            info["models"] = {
                m: {
                    "digest": (installed.get(m) or installed.get(f"{m}:latest") or {}).get(
                        "digest"
                    ),
                    "details": (installed.get(m) or installed.get(f"{m}:latest") or {}).get(
                        "details"
                    ),
                }
                for m in models
            }
        except (httpx.HTTPError, ValueError) as exc:
            info["describe_error"] = str(exc)
        return info
