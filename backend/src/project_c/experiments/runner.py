"""Experiment runner: executes (or resumes) a stored run and persists every round."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict

from project_c.agents.agent import Agent, build_population
from project_c.benchmarks.base import BenchmarkItem
from project_c.dynamics.synchronous import commit_round, run_round
from project_c.experiments.setup import Prepared, prepare
from project_c.inference import (
    DEFAULT_ENDPOINT,
    InferenceProvider,
    InferenceRouter,
    make_router,
)
from project_c.metrics import compute_run_metrics, core
from project_c.schemas.config import ExperimentConfig
from project_c.schemas.records import AgentTurn, RoundRecord
from project_c.storage.store import EventLog, RunStore, now_iso
from project_c.storage.tables import write_run_tables
from project_c.utils.seeding import derive_rng


class ExperimentRunner:
    def __init__(
        self,
        store: RunStore,
        run_id: str,
        provider: InferenceProvider | None = None,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.config: ExperimentConfig = store.read_config(run_id)
        self.provider = provider
        self.events = EventLog(store.events_path(run_id))
        self._calls_done = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._t0 = 0.0
        self._calls_total = 0
        # Failure accounting, persisted with the session record in the manifest.
        self._stats = {"failed_calls": 0, "retried_calls": 0, "retry_attempts": 0}

    # ------------------------------------------------------------------------------------
    async def run(self) -> str:
        """Run to completion. Returns the final status. Re-raises ``CancelledError``."""
        store, run_id = self.store, self.run_id
        # A router (endpoint routing, per-endpoint concurrency, retries) always fronts the
        # provider(s); a router passed in by the caller is theirs to close.
        owns_router = not isinstance(self.provider, InferenceRouter)
        session: dict = {"started_at": now_iso(), "finished_at": None, "status": "running"}
        status = "failed"
        try:
            store.set_status(run_id, "running")
            if owns_router:
                self.provider = make_router(self.config.inference, default_provider=self.provider)
            prepared = prepare(self.config)
            stored_ids = [q["id"] for q in store.read_questions(run_id)]
            if stored_ids != [i.question_id for i in prepared.items]:
                # e.g. a different Python/dataset version re-sampled the benchmark: continuing
                # would mix questions across sessions. Pin `benchmark.question_ids` to avoid this.
                raise ValueError(
                    "the benchmark now yields different questions than when this run was created"
                    f" ({len(stored_ids)} stored); refusing to continue a run on another sample"
                )
            store.repair_trajectories(run_id)
            existing = store.read_rounds(run_id)
            session["endpoints"] = await self._record_provider_info(prepared)
            self._calls_total = prepared.estimated_calls
            self._calls_done = sum(len(r.agents) for r in existing)
            self._tokens_in = sum(t.input_tokens or 0 for r in existing for t in r.agents)
            self._tokens_out = sum(t.output_tokens or 0 for r in existing for t in r.agents)
            self._t0 = time.perf_counter()
            self.events.emit(
                "run_started",
                resumed=bool(existing),
                total_calls=self._calls_total,
                completed_calls=self._calls_done,
                n_questions=len(prepared.items),
                rounds=self.config.dynamics.rounds,
            )
            await self._run_questions(prepared, existing)
            metrics = compute_run_metrics(
                self.config, store.read_questions(run_id), store.read_rounds(run_id)
            )
            store.write_metrics(run_id, metrics)
            write_run_tables(store, run_id)  # derived Parquet datasets
            store.set_summary(run_id, metrics)
            status = "completed"
            store.set_status(run_id, status)
        except asyncio.CancelledError:
            status = "cancelled"
            store.set_status(run_id, status)
            raise
        except Exception as exc:  # noqa: BLE001 - persisted and surfaced to the user
            status = "failed"
            store.set_status(run_id, status, error=f"{type(exc).__name__}: {exc}")
            self.events.emit("error", message=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            session.update(finished_at=now_iso(), status=status, inference_stats=dict(self._stats))
            manifest = store.read_manifest(run_id)
            store.update_manifest(run_id, sessions=[*manifest.get("sessions", []), session])
            self.events.emit(
                "run_finished",
                status=status,
                elapsed_s=time.perf_counter() - self._t0 if self._t0 else 0.0,
                completed_calls=self._calls_done,
                total_calls=self._calls_total,
            )
            if owns_router and self.provider is not None:
                await self.provider.aclose()
        return status

    # ------------------------------------------------------------------------------------
    async def _record_provider_info(self, prepared: Prepared) -> dict:
        """Describe every endpoint in use (engine version, served checkpoints, declared
        quantisation/context) and verify declared settings against what the server reports.

        Raises ``ValueError`` *before any inference* if the endpoint cannot honour the declared
        experimental conditions, rather than silently running under different ones.
        """
        assert isinstance(self.provider, InferenceRouter)
        by_endpoint: dict[str, list[str]] = defaultdict(list)
        for a in prepared.agents:
            models = by_endpoint[a.endpoint or DEFAULT_ENDPOINT]
            if a.model not in models:
                models.append(a.model)
        info = await self.provider.describe_all(dict(by_endpoint))
        self._verify_endpoints(info)
        manifest = self.store.read_manifest(self.run_id)
        if "provider_info" not in manifest:  # first session: the reference provenance of the run
            self.store.update_manifest(
                self.run_id,
                endpoints=info,
                provider_info=info.get(DEFAULT_ENDPOINT) or next(iter(info.values()), {}),
            )
        else:  # resumed: flag engine changes between sessions
            for name, now in info.items():
                before = manifest.get("endpoints", {}).get(name)
                if before is None:
                    continue
                if before.get("version") != now.get("version"):
                    self.events.emit(
                        "warning",
                        kind="engine_changed",
                        message=f"endpoint '{name}' engine version changed between sessions: "
                        f"{before.get('version')} -> {now.get('version')}",
                    )
        return info

    @staticmethod
    def _verify_endpoints(info: dict) -> None:
        for name, ep in info.items():
            declared_ctx = ep.get("declared", {}).get("context_length")
            for model, m in (ep.get("models") or {}).items():
                if not isinstance(m, dict):
                    continue
                if m.get("served") is False:
                    raise ValueError(f"endpoint '{name}' does not serve model '{model}'")
                served_ctx = m.get("max_model_len")
                if declared_ctx and served_ctx and declared_ctx > served_ctx:
                    raise ValueError(
                        f"endpoint '{name}' serves '{model}' with max_model_len={served_ctx}, "
                        f"below the declared context_length={declared_ctx}"
                    )

    async def _run_questions(self, prepared: Prepared, existing: list[RoundRecord]) -> None:
        cfg = self.config
        completed: dict[str, dict[int, RoundRecord]] = defaultdict(dict)
        for rec in existing:
            completed[rec.question_id][rec.round] = rec

        for q_index, item in enumerate(prepared.items):
            agents = build_population(cfg)
            done = completed.get(item.question_id, {})
            last_done = -1
            for r in range(cfg.dynamics.rounds + 1):  # restore state from checkpoints
                if r not in done:
                    break
                commit_round(agents, done[r].agents)
                last_done = r
            if last_done == cfg.dynamics.rounds:
                continue
            self.events.emit(
                "question_start",
                question_id=item.question_id,
                question_index=q_index,
                text=item.text,
                resume_round=last_done + 1,
            )
            for r in range(last_done + 1, cfg.dynamics.rounds + 1):
                await self._run_one_round(prepared, item, agents, r)

    async def _run_one_round(
        self, prepared: Prepared, item: BenchmarkItem, agents: list[Agent], r: int
    ) -> None:
        assert self.provider is not None

        async def on_call(turn: AgentTurn) -> None:
            self._calls_done += 1
            self._tokens_in += turn.input_tokens or 0
            self._tokens_out += turn.output_tokens or 0
            self.events.emit(
                "call",
                question_id=item.question_id,
                round=r,
                agent_id=turn.agent_id,
                model=turn.model,
                family=turn.family,
                endpoint=turn.endpoint,
                attempts=turn.attempts,
                answer=turn.answer,
                correct=turn.correct,
                parse_status=turn.parse_status,
                transition=turn.transition,
                latency_s=turn.latency_s,
                completed_calls=self._calls_done,
                total_calls=self._calls_total,
                input_tokens=self._tokens_in,
                output_tokens=self._tokens_out,
                elapsed_s=time.perf_counter() - self._t0,
            )
            if turn.parse_status == "error":
                self._stats["failed_calls"] += 1
            if turn.attempts > 1:
                self._stats["retried_calls"] += 1
                self._stats["retry_attempts"] += turn.attempts - 1
                self.events.emit(
                    "warning",
                    question_id=item.question_id,
                    round=r,
                    agent_id=turn.agent_id,
                    kind="retry",
                    message=f"{turn.attempts} attempts (identical request re-sent): "
                    + "; ".join(f"#{a['attempt']} {a['kind']}" for a in turn.retry_log),
                )
            if "context_budget_exceeded" in turn.provider_metadata:
                self.events.emit(
                    "warning",
                    question_id=item.question_id,
                    round=r,
                    agent_id=turn.agent_id,
                    kind="context_budget",
                    message="prompt + max_tokens exceeds the declared context_length; the "
                    "engine may have truncated the prompt",
                )
            if turn.parse_status != "ok":
                self.events.emit(
                    "warning",
                    question_id=item.question_id,
                    round=r,
                    agent_id=turn.agent_id,
                    message=turn.error or "response contained no parsable final answer",
                    kind=turn.parse_status,
                )

        self.events.emit("round_start", question_id=item.question_id, round=r)
        turns = await run_round(
            run_id=self.run_id,
            round_idx=r,
            question=item,
            agents=agents,
            adjacency=prepared.adjacency,
            config=self.config,
            provider=self.provider,
            on_call=on_call,
        )
        commit_round(agents, turns)  # simultaneous commit
        record = RoundRecord(
            run_id=self.run_id, question_id=item.question_id, round=r, agents=turns
        )
        self.store.append_round(record)  # checkpoint
        answers = [t.answer for t in turns]
        winner, _ = core.majority_vote(
            answers,
            self.config.aggregation.tie_break,
            derive_rng(self.config.seed, "tie_break", item.question_id, r),
        )
        self.events.emit(
            "round_complete",
            question_id=item.question_id,
            round=r,
            answers={t.agent_id: t.answer for t in turns},
            correct={t.agent_id: t.correct for t in turns},
            majority_answer=winner,
            consensus=core.consensus(answers),
            entropy=core.answer_entropy(answers),
        )
