"""Raw-result exports shared by the API and the CLI.

Formats: ``json`` (everything in one document), ``jsonl`` (append-only trajectory records),
``csv`` (one row per agent response), ``parquet`` (zip of the derived datasets) and ``bundle``
(a self-describing zip of the complete run directory plus checksums, for archiving a result or
moving it to another machine).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from typing import Any

from project_c.metrics.summary import compute_run_metrics
from project_c.schemas.records import RoundRecord
from project_c.storage.store import RunStore
from project_c.storage.tables import data_dir, write_run_tables

FORMATS = ("json", "jsonl", "csv", "parquet", "bundle")

# The first block is the original column order; later columns were appended in Milestone 2.
CSV_COLUMNS = [
    "question_id", "round", "agent_id", "model", "family", "answer", "answer_raw",
    "parse_status", "correct", "previous_answer", "previous_correct", "transition",
    "input_tokens", "output_tokens", "latency_s", "stop_reason", "peers_seen",
    "ground_truth", "condition", "provider", "endpoint", "attempts", "seed", "temperature",
    "top_p", "max_tokens", "error",
]  # fmt: skip


@dataclass
class Exported:
    body: bytes
    media_type: str
    filename: str


class RunStillActive(RuntimeError):
    """Parquet/bundle exports need a finished run (they regenerate derived datasets)."""


def rounds_to_csv(
    rounds: list[RoundRecord], truth: dict[str, str | None] | None = None, condition: str = ""
) -> str:
    truth = truth or {}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for rec in rounds:
        for t in rec.agents:
            p = t.request_params
            w.writerow(
                [
                    rec.question_id, rec.round, t.agent_id, t.model, t.family, t.answer,
                    t.answer_raw, t.parse_status, t.correct, t.previous_answer,
                    t.previous_correct, t.transition, t.input_tokens, t.output_tokens,
                    t.latency_s, t.stop_reason, ";".join(p_.agent_id for p_ in t.peers_seen),
                    truth.get(rec.question_id), condition, t.provider, t.endpoint, t.attempts,
                    p.get("seed"), p.get("temperature"), p.get("top_p"), p.get("max_tokens"),
                    t.error,
                ]
            )  # fmt: skip
    return buf.getvalue()


def _truth(store: RunStore, run_id: str) -> dict[str, str | None]:
    return {q["id"]: q.get("ground_truth") for q in store.read_questions(run_id)}


def _parquet_zip(store: RunStore, run_id: str) -> bytes:
    write_run_tables(store, run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(data_dir(store, run_id).glob("*.parquet")):
            zf.write(f, f.name)
    return buf.getvalue()


def bundle_zip(store: RunStore, run_id: str) -> bytes:
    """Complete run directory (config, manifest, questions, raw trajectories, events, metrics,
    Parquet) + ``results.csv`` + ``SHA256SUMS``. Metrics and Parquet are regenerated from the
    raw trajectory so the bundle is internally consistent."""
    config = store.read_config(run_id)
    questions = store.read_questions(run_id)
    rounds = store.read_rounds(run_id)
    metrics = compute_run_metrics(config, questions, rounds)
    write_run_tables(store, run_id)
    rd = store.run_dir(run_id)
    files: dict[str, bytes] = {
        "config.json": (rd / "config.json").read_bytes(),
        "manifest.json": (rd / "manifest.json").read_bytes(),
        "questions.json": (rd / "questions.json").read_bytes(),
        "trajectories.jsonl": (rd / "trajectories.jsonl").read_bytes(),
        "events.jsonl": (rd / "events.jsonl").read_bytes(),
        "metrics.json": json.dumps(metrics, indent=2).encode(),
        "results.csv": rounds_to_csv(
            rounds, _truth(store, run_id), config.dynamics.condition
        ).encode(),
    }
    for f in sorted(data_dir(store, run_id).glob("*.parquet")):
        files[f"data/{f.name}"] = f.read_bytes()
    sums = "".join(
        f"{hashlib.sha256(body).hexdigest()}  {name}\n" for name, body in sorted(files.items())
    )
    files["SHA256SUMS"] = sums.encode()
    files["README.txt"] = (
        f"Project C run {run_id}\n"
        "trajectories.jsonl is the source of truth (raw prompts and responses); results.csv and\n"
        "data/*.parquet are derived. Verify with `shasum -a 256 -c SHA256SUMS`.\n"
        "The directory can be placed under results/runs/ of any Project C checkout.\n"
    ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in files.items():
            zf.writestr(f"{run_id}/{name}", body)
    return buf.getvalue()


def export_run(store: RunStore, run_id: str, fmt: str, *, active: bool = False) -> Exported:
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of: {', '.join(FORMATS)}")
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    if fmt in ("parquet", "bundle") and active:
        raise RunStillActive("run is still active; export Parquet/bundle when it finishes")
    rounds = store.read_rounds(run_id)
    if fmt == "jsonl":
        body = "\n".join(r.model_dump_json() for r in rounds) + "\n"
        return Exported(body.encode(), "application/x-ndjson", f"{run_id}.jsonl")
    if fmt == "csv":
        body = rounds_to_csv(rounds, _truth(store, run_id), run["condition"])
        return Exported(body.encode(), "text/csv", f"{run_id}.csv")
    if fmt == "parquet":
        return Exported(_parquet_zip(store, run_id), "application/zip", f"{run_id}_parquet.zip")
    if fmt == "bundle":
        return Exported(bundle_zip(store, run_id), "application/zip", f"{run_id}_bundle.zip")
    doc: dict[str, Any] = {
        "run": {k: v for k, v in run.items() if k != "config"},
        "config": json.loads((store.run_dir(run_id) / "config.json").read_text()),
        "manifest": store.read_manifest(run_id),
        "questions": store.read_questions(run_id),
        "metrics": store.read_metrics(run_id),
        "trajectories": [r.model_dump(mode="json") for r in rounds],
    }
    return Exported(json.dumps(doc, indent=2).encode(), "application/json", f"{run_id}.json")


COMPARISON_COLUMNS = [
    "run_id", "name", "condition", "round", "n_questions", "individual_accuracy",
    "individual_accuracy_lo", "individual_accuracy_hi", "collective_accuracy",
    "collective_accuracy_lo", "collective_accuracy_hi", "pooled_vote_accuracy",
    "pooled_vote_accuracy_lo", "pooled_vote_accuracy_hi", "mean_answer_entropy",
    "mean_consensus", "erroneous_consensus", "erroneous_consensus_lo", "erroneous_consensus_hi",
    "p_correction", "p_corruption", "mean_error_correlation", "cumulative_calls",
    "cumulative_tokens",
]  # fmt: skip


def comparison_csv(payload: dict[str, Any]) -> str:
    """Flatten a :func:`compare_runs` payload to one row per (run, round)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COMPARISON_COLUMNS)
    for run in payload["runs"]:
        for pt in run["series"]:
            ic, cc, ec = (
                pt["individual_accuracy_ci"],
                pt["collective_accuracy_ci"],
                pt["erroneous_consensus_ci"],
            )
            pv = pt["pooled_vote_accuracy_ci"] or [None, None]
            w.writerow(
                [
                    run["id"], run["name"], run["condition"], pt["round"], pt["n_questions"],
                    pt["individual_accuracy"], ic[0], ic[1], pt["collective_accuracy"], cc[0],
                    cc[1], pt["pooled_vote_accuracy"], pv[0], pv[1], pt["mean_answer_entropy"],
                    pt["mean_consensus"], pt["erroneous_consensus"], ec[0], ec[1],
                    pt["p_correction"], pt["p_corruption"], pt["mean_error_correlation"],
                    pt["cumulative_calls"], pt["cumulative_tokens"],
                ]
            )  # fmt: skip
    return buf.getvalue()
