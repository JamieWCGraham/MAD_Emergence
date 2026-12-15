"""Structured Parquet datasets derived from a run's append-only JSONL trajectory.

``trajectories.jsonl`` is the source of truth (raw requests/responses, append-only). The Parquet
files under ``<run>/data/`` are *derived* and can be regenerated at any time:

* ``turns.parquet``        one row per agent response (analysis-friendly, no large text)
* ``turn_text.parquet``    exact prompts, raw outputs and reasoning for those rows
* ``question_rounds.parquet``  one row per (question, round): plurality answer, entropy, consensus
* ``round_metrics.parquet``    one row per round: aggregate observables
* ``edges.parquet``        the interaction graph as an edge list (receiver <- sender)
* ``agent_correlations.parquet``  pairwise error correlation of agents per round

All paths inside a run directory are relative, so a results directory can be copied between a
laptop and a RunPod volume unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from project_c.metrics.summary import compute_run_metrics
from project_c.storage.store import RunStore

DATA_DIRNAME = "data"

TURNS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("question_id", pa.string()),
        ("round", pa.int32()),
        ("agent_id", pa.string()),
        ("model", pa.string()),
        ("family", pa.string()),
        ("ground_truth", pa.string()),
        ("answer", pa.string()),
        ("answer_raw", pa.string()),
        ("parse_status", pa.string()),
        ("correct", pa.bool_()),
        ("previous_answer", pa.string()),
        ("previous_correct", pa.bool_()),
        ("transition", pa.string()),
        ("n_peers", pa.int32()),
        ("peers_seen", pa.string()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("latency_s", pa.float64()),
        ("stop_reason", pa.string()),
        ("provider", pa.string()),
        ("endpoint", pa.string()),
        ("attempts", pa.int32()),
        ("seed", pa.int64()),
        ("temperature", pa.float64()),
        ("error", pa.string()),
    ]
)
TURN_TEXT_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("question_id", pa.string()),
        ("round", pa.int32()),
        ("agent_id", pa.string()),
        ("messages_json", pa.string()),
        ("raw_text", pa.string()),
        ("reasoning", pa.string()),
    ]
)
QUESTION_ROUNDS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("question_id", pa.string()),
        ("round", pa.int32()),
        ("majority_answer", pa.string()),
        ("majority_correct", pa.bool_()),
        ("tie_broken", pa.bool_()),
        ("entropy_bits", pa.float64()),
        ("consensus", pa.float64()),
        ("n_correct", pa.int32()),
        ("n_valid", pa.int32()),
        ("n_agents", pa.int32()),
        ("erroneous_consensus", pa.bool_()),
    ]
)
ROUND_METRICS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("round", pa.int32()),
        ("n_questions", pa.int32()),
        ("individual_accuracy", pa.float64()),
        ("n_valid", pa.int32()),
        ("n_invalid", pa.int32()),
        ("parser_coverage", pa.float64()),
        ("collective_accuracy", pa.float64()),
        ("mean_answer_entropy_bits", pa.float64()),
        ("mean_consensus", pa.float64()),
        ("erroneous_consensus_frequency", pa.float64()),
        ("p_correction", pa.float64()),
        ("p_corruption", pa.float64()),
        ("input_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("condition", pa.string()),
        ("individual_accuracy_lo", pa.float64()),
        ("individual_accuracy_hi", pa.float64()),
        ("collective_accuracy_lo", pa.float64()),
        ("collective_accuracy_hi", pa.float64()),
        ("pooled_vote_accuracy", pa.float64()),
        ("pooled_vote_accuracy_lo", pa.float64()),
        ("pooled_vote_accuracy_hi", pa.float64()),
        ("erroneous_consensus_lo", pa.float64()),
        ("erroneous_consensus_hi", pa.float64()),
        ("mean_error_correlation", pa.float64()),
        ("mean_error_correlation_cross_family", pa.float64()),
        ("cumulative_calls", pa.int64()),
        ("cumulative_tokens", pa.int64()),
    ]
)
AGENT_CORRELATIONS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("round", pa.int32()),
        ("agent_a", pa.string()),
        ("agent_b", pa.string()),
        ("correlation", pa.float64()),
        ("n_shared_questions", pa.int32()),
    ]
)
EDGES_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("receiver", pa.string()),
        ("sender", pa.string()),
    ]
)

SCHEMAS: dict[str, pa.Schema] = {
    "turns": TURNS_SCHEMA,
    "turn_text": TURN_TEXT_SCHEMA,
    "question_rounds": QUESTION_ROUNDS_SCHEMA,
    "round_metrics": ROUND_METRICS_SCHEMA,
    "edges": EDGES_SCHEMA,
    "agent_correlations": AGENT_CORRELATIONS_SCHEMA,
}


def data_dir(store: RunStore, run_id: str) -> Path:
    return store.run_dir(run_id) / DATA_DIRNAME


def _write(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pylist(rows, schema=schema) if rows else schema.empty_table()
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def write_run_tables(store: RunStore, run_id: str) -> Path:
    """(Re)generate all derived Parquet datasets for a run from its JSONL source of truth."""
    config = store.read_config(run_id)
    questions = store.read_questions(run_id)
    truth = {q["id"]: q.get("ground_truth") for q in questions}
    records = store.read_rounds(run_id)
    metrics = compute_run_metrics(config, questions, records)
    manifest = store.read_manifest(run_id)

    turns, texts = [], []
    for rec in records:
        for t in rec.agents:
            key = {"run_id": run_id, "question_id": rec.question_id, "round": rec.round}
            turns.append(
                {
                    **key,
                    "agent_id": t.agent_id,
                    "model": t.model,
                    "family": t.family,
                    "ground_truth": truth.get(rec.question_id),
                    "answer": t.answer,
                    "answer_raw": t.answer_raw,
                    "parse_status": t.parse_status,
                    "correct": t.correct,
                    "previous_answer": t.previous_answer,
                    "previous_correct": t.previous_correct,
                    "transition": t.transition,
                    "n_peers": len(t.peers_seen),
                    "peers_seen": ",".join(p.agent_id for p in t.peers_seen),
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "latency_s": t.latency_s,
                    "stop_reason": t.stop_reason,
                    "provider": t.provider,
                    "endpoint": t.endpoint,
                    "attempts": t.attempts,
                    "seed": t.request_params.get("seed"),
                    "temperature": t.request_params.get("temperature"),
                    "error": t.error,
                }
            )
            texts.append(
                {
                    **key,
                    "agent_id": t.agent_id,
                    "messages_json": json.dumps(t.messages),
                    "raw_text": t.raw_text,
                    "reasoning": t.reasoning,
                }
            )

    question_rounds = [
        {
            "run_id": run_id,
            "question_id": qid,
            "round": row["round"],
            "majority_answer": row["majority_answer"],
            "majority_correct": row["majority_correct"],
            "tie_broken": row["tie_broken"],
            "entropy_bits": row["entropy"],
            "consensus": row["consensus"],
            "n_correct": row["n_correct"],
            "n_valid": row["n_valid"],
            "n_agents": row["n_agents"],
            "erroneous_consensus": row["erroneous_consensus"],
        }
        for qid, rows in metrics["per_question"].items()
        for row in rows
    ]
    round_metrics = [
        {
            "run_id": run_id,
            "round": r["round"],
            "n_questions": r["n_questions"],
            "individual_accuracy": r["individual"]["accuracy"],
            "n_valid": r["individual"]["n_valid"],
            "n_invalid": r["individual"]["n_invalid"],
            "parser_coverage": r["parser_coverage"],
            "collective_accuracy": r["collective"]["accuracy"],
            "mean_answer_entropy_bits": r["mean_answer_entropy"],
            "mean_consensus": r["mean_consensus"],
            "erroneous_consensus_frequency": r["erroneous_consensus"]["frequency"],
            "p_correction": (r["transitions"] or {}).get("p_correction"),
            "p_corruption": (r["transitions"] or {}).get("p_corruption"),
            "input_tokens": r["tokens"]["input"],
            "output_tokens": r["tokens"]["output"],
            "condition": metrics["condition"],
            "individual_accuracy_lo": r["ci"]["individual_accuracy"]["lo"],
            "individual_accuracy_hi": r["ci"]["individual_accuracy"]["hi"],
            "collective_accuracy_lo": r["ci"]["collective_accuracy"]["lo"],
            "collective_accuracy_hi": r["ci"]["collective_accuracy"]["hi"],
            "pooled_vote_accuracy": (r["pooled_vote"] or {}).get("accuracy"),
            "pooled_vote_accuracy_lo": ((r["pooled_vote"] or {}).get("ci") or {}).get("lo"),
            "pooled_vote_accuracy_hi": ((r["pooled_vote"] or {}).get("ci") or {}).get("hi"),
            "erroneous_consensus_lo": r["ci"]["erroneous_consensus"]["lo"],
            "erroneous_consensus_hi": r["ci"]["erroneous_consensus"]["hi"],
            "mean_error_correlation": (r["error_correlation"] or {}).get("mean"),
            "mean_error_correlation_cross_family": (r["error_correlation"] or {}).get(
                "mean_cross_family"
            ),
            "cumulative_calls": r["cumulative"]["calls"],
            "cumulative_tokens": r["cumulative"]["tokens"],
        }
        for r in metrics["rounds"]
    ]
    correlations = []
    for r in metrics["rounds"]:
        ec = r["error_correlation"]
        if ec is None:
            continue
        ids = ec["agents"]
        for i, a in enumerate(ids):
            for j in range(i + 1, len(ids)):
                correlations.append(
                    {
                        "run_id": run_id,
                        "round": r["round"],
                        "agent_a": a,
                        "agent_b": ids[j],
                        "correlation": ec["matrix"][i][j],
                        "n_shared_questions": ec["n_shared_questions"][i][j],
                    }
                )
    ids = [a["id"] for a in manifest["population"]]
    adjacency = manifest["adjacency"]
    edges = [
        {"run_id": run_id, "receiver": ids[i], "sender": ids[j]}
        for i, row in enumerate(adjacency)
        for j, v in enumerate(row)
        if v
    ]

    out = data_dir(store, run_id)
    out.mkdir(exist_ok=True)
    _write(out / "turns.parquet", turns, TURNS_SCHEMA)
    _write(out / "turn_text.parquet", texts, TURN_TEXT_SCHEMA)
    _write(out / "question_rounds.parquet", question_rounds, QUESTION_ROUNDS_SCHEMA)
    _write(out / "round_metrics.parquet", round_metrics, ROUND_METRICS_SCHEMA)
    _write(out / "edges.parquet", edges, EDGES_SCHEMA)
    _write(out / "agent_correlations.parquet", correlations, AGENT_CORRELATIONS_SCHEMA)
    return out
