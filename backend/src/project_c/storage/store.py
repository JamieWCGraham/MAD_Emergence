"""Run storage: SQLite index/metadata + JSONL trajectories.

Layout (never overwritten; resuming only appends)::

    results/
      index.sqlite                  run index and metadata
      runs/<run_id>/
        config.json                 immutable configuration snapshot (read-only file)
        manifest.json               provenance: git hash, providers, models, seeds, adjacency...
        questions.json              benchmark items used (ground truth included, for analysis)
        trajectories.jsonl          one RoundRecord per (question, round) = resume checkpoints
        events.jsonl                progress events (replayed by the SSE endpoint)
        metrics.json                final aggregate metrics
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from project_c.paths import repo_root
from project_c.schemas.config import ExperimentConfig
from project_c.schemas.records import RoundRecord

ACTIVE_STATUSES = ("created", "running")
RESUMABLE_STATUSES = ("cancelled", "failed", "interrupted")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    population_size INTEGER,
    model_composition TEXT,
    topology TEXT,
    benchmark TEXT,
    rounds INTEGER,
    n_questions INTEGER,
    provider TEXT,
    final_collective_accuracy REAL,
    total_tokens INTEGER,
    error TEXT,
    config_json TEXT NOT NULL
);
"""

# Columns added after the first release; applied to existing databases on open.
_MIGRATIONS = {
    "condition": "TEXT",
    "final_individual_accuracy": "REAL",
    "summary_json": "TEXT",  # headline metrics with confidence intervals
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run_id() -> str:
    return f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_root(), capture_output=True, text=True, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _model_composition(config: ExperimentConfig) -> dict[str, int]:
    """Agents per model id (groups sharing a model id, e.g. with different prompts, add up)."""
    out: dict[str, int] = {}
    for m in config.population.models:
        out[m.id] = out.get(m.id, 0) + m.count
    return out


def _write_json(path: Path, data: Any, readonly: bool = False) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=False))
    if readonly:
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite"
        with self._db() as db:
            db.executescript(_SCHEMA)
            have = {r["name"] for r in db.execute("PRAGMA table_info(runs)")}
            for column, decl in _MIGRATIONS.items():
                if column not in have:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {column} {decl}")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit/rollback
                yield db
        finally:
            db.close()

    # ---- paths -----------------------------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def _path(self, run_id: str, name: str) -> Path:
        return self.run_dir(run_id) / name

    # ---- creation --------------------------------------------------------------------------
    def create_run(
        self,
        config: ExperimentConfig,
        manifest: dict[str, Any],
        questions: list[dict[str, Any]],
    ) -> str:
        run_id = new_run_id()
        rd = self.run_dir(run_id)
        rd.mkdir(parents=True, exist_ok=False)  # never reuse/overwrite an existing run
        _write_json(rd / "config.json", config.model_dump(mode="json"), readonly=True)
        _write_json(rd / "manifest.json", {"run_id": run_id, **manifest})
        _write_json(rd / "questions.json", questions)
        (rd / "trajectories.jsonl").touch()
        (rd / "events.jsonl").touch()
        ts = now_iso()
        with self._db() as db:
            db.execute(
                "INSERT INTO runs (id, name, status, created_at, updated_at, population_size,"
                " model_composition, topology, benchmark, rounds, n_questions, provider,"
                " config_json, condition) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    config.name,
                    "created",
                    ts,
                    ts,
                    config.population.size,
                    json.dumps(_model_composition(config)),
                    config.topology.type + (" (directed)" if config.topology.directed else ""),
                    config.benchmark.name,
                    config.dynamics.rounds,
                    len(questions),
                    config.inference.provider,
                    json.dumps(config.model_dump(mode="json")),
                    config.dynamics.condition,
                ),
            )
        return run_id

    # ---- index -----------------------------------------------------------------------------
    def set_status(self, run_id: str, status: str, error: str | None = None) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE runs SET status=?, error=?, updated_at=? WHERE id=?",
                (status, error, now_iso(), run_id),
            )

    def set_summary(self, run_id: str, metrics: dict[str, Any]) -> None:
        final = (metrics.get("rounds") or [None])[-1]
        summary = {
            "condition": metrics.get("condition"),
            "headline": metrics.get("headline"),
            "final_individual_ci": (final or {}).get("ci", {}).get("individual_accuracy"),
            "final_mean_consensus": (final or {}).get("mean_consensus"),
            "final_erroneous_consensus": ((final or {}).get("erroneous_consensus") or {}).get(
                "frequency"
            ),
            "mean_error_correlation": ((final or {}).get("error_correlation") or {}).get("mean"),
            "total_calls": metrics.get("total_calls"),
        }
        with self._db() as db:
            db.execute(
                "UPDATE runs SET final_collective_accuracy=?, final_individual_accuracy=?,"
                " total_tokens=?, summary_json=?, updated_at=? WHERE id=?",
                (
                    metrics.get("final_collective_accuracy"),
                    metrics.get("final_individual_accuracy"),
                    metrics.get("total_tokens"),
                    json.dumps(summary),
                    now_iso(),
                    run_id,
                ),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._row(row) if row else None

    def list_runs(self) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY created_at DESC, id DESC").fetchall()
        return [self._row(r) for r in rows]

    def mark_interrupted(self) -> list[str]:
        """Runs left 'running' by a previous process were interrupted; flag them resumable."""
        with self._db() as db:
            ids = [
                r["id"]
                for r in db.execute(
                    "SELECT id FROM runs WHERE status IN ('created','running')"
                ).fetchall()
            ]
            db.execute(
                "UPDATE runs SET status='interrupted', updated_at=? "
                "WHERE status IN ('created','running')",
                (now_iso(),),
            )
        return ids

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["model_composition"] = json.loads(d["model_composition"] or "{}")
        d["config"] = json.loads(d.pop("config_json"))
        d["summary"] = json.loads(d.pop("summary_json")) if d.get("summary_json") else None
        d["condition"] = d.get("condition") or d["config"].get("dynamics", {}).get(
            "condition", "debate"
        )
        return d

    # ---- run files -------------------------------------------------------------------------
    def read_config(self, run_id: str) -> ExperimentConfig:
        # API keys are never persisted; supply them via the environment when needed.
        data = json.loads(self._path(run_id, "config.json").read_text())
        return ExperimentConfig.model_validate(data)

    def read_manifest(self, run_id: str) -> dict[str, Any]:
        return json.loads(self._path(run_id, "manifest.json").read_text())

    def update_manifest(self, run_id: str, **fields: Any) -> None:
        manifest = self.read_manifest(run_id)
        manifest.update(fields)
        _write_json(self._path(run_id, "manifest.json"), manifest)

    def read_questions(self, run_id: str) -> list[dict[str, Any]]:
        return json.loads(self._path(run_id, "questions.json").read_text())

    def append_round(self, record: RoundRecord) -> None:
        with open(self._path(record.run_id, "trajectories.jsonl"), "a") as f:
            f.write(record.model_dump_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read_rounds(self, run_id: str) -> list[RoundRecord]:
        lines = [
            ln
            for ln in self._path(run_id, "trajectories.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        out: list[RoundRecord] = []
        for i, line in enumerate(lines):
            try:
                out.append(RoundRecord.model_validate_json(line))
            except ValueError:
                if i == len(lines) - 1:  # torn final write from a crash: not a checkpoint
                    break
                raise
        return out

    def repair_trajectories(self, run_id: str) -> bool:
        """Drop a torn (partially written) final line left by a crash. Returns True if repaired."""
        path = self._path(run_id, "trajectories.jsonl")
        lines = path.read_bytes().split(b"\n")
        tail = lines.pop()  # b"" when the file ends with a newline
        torn = bool(tail)
        if not torn and lines:
            try:
                RoundRecord.model_validate_json(lines[-1])
            except ValueError:
                lines.pop()
                torn = True
        if torn:
            path.write_bytes(b"".join(ln + b"\n" for ln in lines))
        return torn

    def write_metrics(self, run_id: str, metrics: dict[str, Any]) -> None:
        _write_json(self._path(run_id, "metrics.json"), metrics)

    def read_metrics(self, run_id: str) -> dict[str, Any] | None:
        path = self._path(run_id, "metrics.json")
        return json.loads(path.read_text()) if path.exists() else None

    # ---- events ----------------------------------------------------------------------------
    def events_path(self, run_id: str) -> Path:
        return self._path(run_id, "events.jsonl")

    def read_events(self, run_id: str, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        """Read complete event lines starting at byte ``offset``; returns (events, new_offset)."""
        path = self.events_path(run_id)
        events: list[dict[str, Any]] = []
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
        consumed = 0
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break  # partial write; pick it up next poll
            consumed += len(line)
            if line.strip():
                events.append(json.loads(line))
        return events, offset + consumed


class EventLog:
    """Append-only event log with monotonically increasing sequence numbers."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.seq = 0
        if path.exists():
            with open(path, "rb") as f:
                self.seq = sum(1 for line in f if line.strip())

    def emit(self, type_: str, **data: Any) -> dict[str, Any]:
        self.seq += 1
        event = {"seq": self.seq, "type": type_, "ts": now_iso(), **data}
        with open(self.path, "a") as f:
            f.write(json.dumps(event) + "\n")
        return event
