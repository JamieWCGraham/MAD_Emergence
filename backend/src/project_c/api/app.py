"""FastAPI application. Binds to localhost by default (see project_c.cli ``serve``)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from project_c import __version__
from project_c.agents.registry import load_registry
from project_c.api.manager import ProviderFactory, RunConflict, RunManager
from project_c.benchmarks.base import available_benchmarks
from project_c.dynamics.prompts import ANSWER_MARKER, TEMPLATE_VERSION, default_system_prompt
from project_c.experiments.setup import create_run, validate
from project_c.inference import make_provider
from project_c.metrics import compute_run_metrics
from project_c.paths import results_dir as default_results_dir
from project_c.schemas.config import ExperimentConfig, InferenceConfig
from project_c.storage import analytics
from project_c.storage.store import ACTIVE_STATUSES, RunStore
from project_c.storage.tables import data_dir, write_run_tables
from project_c.topology.graphs import TOPOLOGY_TYPES

POLL_INTERVAL_S = 0.25


class SqlQuery(BaseModel):
    sql: str
    limit: int = 1000


def create_app(
    results_dir: Path | None = None,
    provider_factory: ProviderFactory | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    store = RunStore(results_dir or default_results_dir())
    manager = RunManager(store, provider_factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        store.mark_interrupted()  # runs left active by a previous process are resumable
        yield
        await manager.shutdown()

    app = FastAPI(title="Project C", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.manager = manager

    @app.exception_handler(ValueError)
    async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def run_or_404(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"unknown experiment: {run_id}")
        return run

    # ---- discovery -------------------------------------------------------------------------
    @app.get("/health")
    async def health(
        provider: str | None = None,
        base_url: str | None = None,
        models: str | None = Query(default=None, description="comma-separated model ids"),
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "ok", "version": __version__}
        if provider:
            prov = make_provider(InferenceConfig(provider=provider, base_url=base_url))  # type: ignore[arg-type]
            try:
                out["inference"] = await prov.health([m for m in (models or "").split(",") if m])
            finally:
                await prov.aclose()
        return out

    @app.get("/models")
    async def list_models(
        provider: str | None = None, base_url: str | None = None
    ) -> dict[str, Any]:
        registry = load_registry()
        out: dict[str, Any] = {"registry": registry, "installed": None}
        if provider and provider != "mock":
            prov = make_provider(InferenceConfig(provider=provider, base_url=base_url))  # type: ignore[arg-type]
            try:
                report = await prov.health()
                out["installed"] = report.get("models") if report.get("available") else None
                out["endpoint_available"] = report.get("available", False)
            finally:
                await prov.aclose()
        return out

    @app.get("/benchmarks")
    async def benchmarks() -> list[dict[str, Any]]:
        return available_benchmarks()

    @app.get("/prompts")
    async def prompts() -> dict[str, Any]:
        """Built-in prompt defaults (what an agent uses when no system prompt is configured)."""
        return {
            "version": TEMPLATE_VERSION,
            "system_prompt": default_system_prompt(TEMPLATE_VERSION),
            "answer_marker": ANSWER_MARKER,
        }

    @app.get("/topologies")
    async def topologies() -> list[dict[str, Any]]:
        return TOPOLOGY_TYPES

    # ---- experiments -----------------------------------------------------------------------
    @app.post("/experiments/validate")
    async def validate_experiment(config: ExperimentConfig) -> dict[str, Any]:
        return validate(config)

    @app.post("/experiments", status_code=201)
    async def start_experiment(config: ExperimentConfig) -> dict[str, Any]:
        run_id = create_run(store, config)
        manager.start(run_id)
        return run_or_404(run_id)

    @app.get("/experiments")
    async def list_experiments() -> list[dict[str, Any]]:
        runs = store.list_runs()
        for r in runs:
            r["active"] = manager.is_active(r["id"])
        return runs

    @app.get("/experiments/{run_id}")
    async def get_experiment(run_id: str) -> dict[str, Any]:
        run = run_or_404(run_id)
        run["active"] = manager.is_active(run_id)
        run["manifest"] = store.read_manifest(run_id)
        run["questions"] = store.read_questions(run_id)
        return run

    @app.get("/experiments/{run_id}/metrics")
    async def get_metrics(run_id: str) -> dict[str, Any]:
        run_or_404(run_id)
        if not manager.is_active(run_id):
            stored = store.read_metrics(run_id)
            if stored is not None:
                return stored
        return compute_run_metrics(
            store.read_config(run_id), store.read_questions(run_id), store.read_rounds(run_id)
        )

    @app.get("/experiments/{run_id}/trajectories")
    async def get_trajectories(
        run_id: str, question_id: str | None = None, round: int | None = None
    ) -> dict[str, Any]:
        run_or_404(run_id)
        rounds = store.read_rounds(run_id)
        if question_id is not None:
            rounds = [r for r in rounds if r.question_id == question_id]
        if round is not None:
            rounds = [r for r in rounds if r.round == round]
        return {
            "questions": store.read_questions(run_id),
            "rounds": [r.model_dump(mode="json") for r in rounds],
        }

    @app.get("/experiments/{run_id}/events")
    async def stream_events(run_id: str, request: Request, after: int = 0) -> StreamingResponse:
        run_or_404(run_id)
        last_id = request.headers.get("last-event-id")
        if last_id and last_id.isdigit():
            after = max(after, int(last_id))

        async def gen() -> AsyncIterator[str]:
            offset = 0
            while True:
                events, offset = store.read_events(run_id, offset)
                for ev in events:
                    if ev["seq"] > after:
                        yield f"id: {ev['seq']}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                if await request.is_disconnected():
                    return
                status = (store.get_run(run_id) or {}).get("status")
                if status not in ACTIVE_STATUSES and not events:
                    yield "event: end\ndata: {}\n\n"
                    return
                if not events:
                    await asyncio.sleep(POLL_INTERVAL_S)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/experiments/{run_id}/cancel")
    async def cancel_experiment(run_id: str) -> dict[str, Any]:
        run_or_404(run_id)
        if not await manager.cancel(run_id):
            raise HTTPException(409, f"run {run_id} is not running")
        return run_or_404(run_id)

    @app.post("/experiments/{run_id}/resume")
    async def resume_experiment(run_id: str) -> dict[str, Any]:
        run_or_404(run_id)
        try:
            manager.start(run_id, resume=True)
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return run_or_404(run_id)

    @app.get("/experiments/{run_id}/export")
    async def export_experiment(run_id: str, format: str = "json") -> Response:
        run = run_or_404(run_id)
        rounds = store.read_rounds(run_id)
        if format == "jsonl":
            body = "\n".join(r.model_dump_json() for r in rounds) + "\n"
            media = "application/x-ndjson"
        elif format == "csv":
            body = _rounds_to_csv(rounds)
            media = "text/csv"
        elif format == "json":
            body = json.dumps(
                {
                    "run": {k: v for k, v in run.items() if k != "config"},
                    "config": json.loads((store.run_dir(run_id) / "config.json").read_text()),
                    "manifest": store.read_manifest(run_id),
                    "questions": store.read_questions(run_id),
                    "metrics": store.read_metrics(run_id),
                    "trajectories": [r.model_dump(mode="json") for r in rounds],
                },
                indent=2,
            )
            media = "application/json"
        elif format == "parquet":
            if manager.is_active(run_id):
                raise HTTPException(409, "run is still active; export Parquet when it finishes")
            write_run_tables(store, run_id)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
                for f in sorted(data_dir(store, run_id).glob("*.parquet")):
                    zf.write(f, f.name)
            return Response(
                buf.getvalue(),
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_parquet.zip"'},
            )
        else:
            raise HTTPException(422, "format must be one of: json, jsonl, csv, parquet")
        ext = {"application/x-ndjson": "jsonl", "text/csv": "csv"}.get(media, "json")
        return Response(
            body,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{run_id}.{ext}"'},
        )

    # ---- analytics (DuckDB over Parquet) -----------------------------------------------------
    @app.get("/analytics/tables")
    async def analytics_tables() -> dict[str, Any]:
        return analytics.describe(store.root)

    @app.post("/analytics/query")
    async def analytics_query(body: SqlQuery) -> dict[str, Any]:
        try:
            return analytics.query(store.root, body.sql, limit=min(body.limit, 10_000))
        except Exception as exc:  # noqa: BLE001 - surface DuckDB's SQL error text to the user
            raise HTTPException(422, str(exc)) from exc

    return app


def _rounds_to_csv(rounds: list[Any]) -> str:
    buf = io.StringIO()
    cols = [
        "question_id", "round", "agent_id", "model", "family", "answer", "answer_raw",
        "parse_status", "correct", "previous_answer", "previous_correct", "transition",
        "input_tokens", "output_tokens", "latency_s", "stop_reason", "peers_seen",
    ]  # fmt: skip
    w = csv.writer(buf)
    w.writerow(cols)
    for rec in rounds:
        for t in rec.agents:
            w.writerow(
                [
                    rec.question_id, rec.round, t.agent_id, t.model, t.family, t.answer,
                    t.answer_raw, t.parse_status, t.correct, t.previous_answer,
                    t.previous_correct, t.transition, t.input_tokens, t.output_tokens,
                    t.latency_s, t.stop_reason, ";".join(p.agent_id for p in t.peers_seen),
                ]
            )  # fmt: skip
    return buf.getvalue()
