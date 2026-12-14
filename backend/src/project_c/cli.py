"""Command line interface: every experiment is executable without the API or frontend."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from project_c.agents.registry import load_registry
from project_c.experiments.runner import ExperimentRunner
from project_c.experiments.setup import create_run, validate
from project_c.inference import make_provider
from project_c.paths import results_dir
from project_c.schemas.config import (
    BenchmarkConfig,
    DynamicsConfig,
    ExperimentConfig,
    InferenceConfig,
    ModelSpec,
    PopulationConfig,
    TopologyConfig,
)
from project_c.storage.store import RunStore


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))


def _fmt(x: Any, pct: bool = False) -> str:
    if x is None:
        return "  -  "
    return f"{x * 100:5.1f}%" if pct else f"{x:5.2f}"


def print_summary(store: RunStore, run_id: str) -> None:
    metrics = store.read_metrics(run_id)
    run = store.get_run(run_id)
    assert run is not None
    print(f"\nRun {run_id}  [{run['status']}]  {run['name']}")
    if not metrics:
        return
    print("round  indiv.acc  collective  entropy(bits)  consensus  err.cons.  corr.  corrupt.")
    for r in metrics["rounds"]:
        t = r["transitions"] or {}
        print(
            f"{r['round']:>5}  {_fmt(r['individual']['accuracy'], True):>9}  "
            f"{_fmt(r['collective']['accuracy'], True):>10}  "
            f"{_fmt(r['mean_answer_entropy']):>13}  "
            f"{_fmt(r['mean_consensus'], True):>9}  "
            f"{_fmt(r['erroneous_consensus']['frequency'], True):>9}  "
            f"{_fmt(t.get('p_correction'), True):>5}  {_fmt(t.get('p_corruption'), True):>8}"
        )
    print(f"calls: {metrics['total_calls']}  tokens: {metrics['total_tokens']}")


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    store = RunStore(Path(args.results_dir) if args.results_dir else results_dir())
    if args.validate_only:
        print(json.dumps(validate(config), indent=2))
        return 0
    run_id = create_run(store, config)
    print(f"created run {run_id}")
    status = asyncio.run(ExperimentRunner(store, run_id).run())
    print_summary(store, run_id)
    print(f"\nTrajectory: {store.run_dir(run_id) / 'trajectories.jsonl'}")
    return 0 if status == "completed" else 1


def cmd_resume(args: argparse.Namespace) -> int:
    store = RunStore(Path(args.results_dir) if args.results_dir else results_dir())
    status = asyncio.run(ExperimentRunner(store, args.run_id).run())
    print_summary(store, args.run_id)
    return 0 if status == "completed" else 1


def cmd_list(args: argparse.Namespace) -> int:
    store = RunStore(Path(args.results_dir) if args.results_dir else results_dir())
    for r in store.list_runs():
        print(f"{r['id']}  {r['status']:<11} {r['name']}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from project_c.storage import analytics

    root = Path(args.results_dir) if args.results_dir else results_dir()
    result = analytics.query(root, args.sql, limit=args.limit, direct=not args.sandboxed)
    cols = result["columns"]
    widths = [
        max(len(str(c)), *(len(_cell(r[i])) for r in result["rows"]), 1)
        if result["rows"]
        else len(str(c))
        for i, c in enumerate(cols)
    ]
    print("  ".join(str(c).ljust(w) for c, w in zip(cols, widths, strict=True)))
    for row in result["rows"]:
        print("  ".join(_cell(v).ljust(w) for v, w in zip(row, widths, strict=True)))
    if result["truncated"]:
        print(f"... truncated at {args.limit} rows")
    return 0


def _cell(v: Any) -> str:
    if v is None:
        return "NULL"
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def cmd_export_parquet(args: argparse.Namespace) -> int:
    from project_c.storage.tables import write_run_tables

    store = RunStore(Path(args.results_dir) if args.results_dir else results_dir())
    for run_id in args.run_ids or [r["id"] for r in store.list_runs()]:
        print(f"{run_id}: {write_run_tables(store, run_id)}")
    return 0


def smoke_config() -> ExperimentConfig:
    return ExperimentConfig(
        name="smoke_test_mock_ring",
        seed=7,
        inference=InferenceConfig(provider="mock", max_concurrency=4),
        population=PopulationConfig(
            models=[ModelSpec(id="mock-a", count=2), ModelSpec(id="mock-b", count=2)]
        ),
        topology=TopologyConfig(type="ring"),
        dynamics=DynamicsConfig(rounds=2, peer_order="randomized"),
        benchmark=BenchmarkConfig(name="synthetic", sample_size=6),
    )


def cmd_smoke(args: argparse.Namespace) -> int:
    """Run a deterministic mock experiment twice and verify identical trajectories."""
    config = smoke_config()
    with tempfile.TemporaryDirectory(prefix="project_c_smoke_") as tmp:
        store = RunStore(Path(args.results_dir) if args.results_dir else Path(tmp))
        digests = []
        for _ in range(2):
            run_id = create_run(store, config)
            status = asyncio.run(ExperimentRunner(store, run_id).run())
            if status != "completed":
                print(f"smoke test FAILED: run ended with status {status}")
                return 1
            rounds = store.read_rounds(run_id)
            expected = config.population.size * 6 * (config.dynamics.rounds + 1)
            n_turns = sum(len(r.agents) for r in rounds)
            if n_turns != expected:
                print(f"smoke test FAILED: expected {expected} turns, got {n_turns}")
                return 1
            digests.append(
                [
                    (r.question_id, r.round, [(t.agent_id, t.answer) for t in r.agents])
                    for r in rounds
                ]
            )
        print_summary(store, run_id)
        if digests[0] != digests[1]:
            print("smoke test FAILED: mock runs are not deterministic")
            return 1
    print("\nsmoke test passed (2 identical deterministic runs)")
    return 0


def _check(label: str, ok: bool, detail: str = "", required: bool = True) -> bool:
    mark = "ok  " if ok else ("FAIL" if required else "warn")
    print(f"[{mark}] {label}" + (f": {detail}" if detail else ""))
    return ok or not required


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    v = sys.version_info
    ok &= _check("Python >= 3.12", v >= (3, 12), f"{v.major}.{v.minor}.{v.micro}")
    for tool, required in (("uv", True), ("node", True), ("npm", True)):
        path = shutil.which(tool)
        detail = path or "not found"
        if path and tool != "uv":
            out = subprocess.run([tool, "--version"], capture_output=True, text=True)
            detail = f"{out.stdout.strip()} ({path})"
        ok &= _check(tool, path is not None, detail, required)
    _check("ollama binary", shutil.which("ollama") is not None,
           shutil.which("ollama") or "not found (brew install ollama); mock provider still works",
           required=False)  # fmt: skip

    wanted = [m["id"] for m in load_registry() if "ollama" in m.get("providers", [])]
    provider = make_provider(InferenceConfig(provider="ollama", base_url=args.base_url))

    async def probe() -> dict[str, Any]:
        try:
            return await provider.health(wanted)
        finally:
            await provider.aclose()

    report = asyncio.run(probe())
    _check("Ollama endpoint", report["available"],
           provider.base_url if report["available"] else report.get("detail", ""),
           required=False)  # fmt: skip
    if report["available"]:
        print(f"       installed models: {', '.join(report['models']) or '(none)'}")
        for m in wanted:
            if m in report["missing_models"]:
                _check(f"model {m}", False, f"missing; run: ollama pull {m}", required=False)
            else:
                g = report["generation"].get(m, {})
                _check(f"model {m} generation", g.get("ok", False), g.get("detail", ""),
                       required=False)  # fmt: skip
    print("\nThe deterministic mock provider needs no models: `make smoke-test`.")
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("project_c.api.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="project-c", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run an experiment from a YAML config")
    p.add_argument("config")
    p.add_argument("--results-dir")
    p.add_argument("--validate-only", action="store_true", help="print the resolved preview only")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="resume an interrupted/cancelled/failed run")
    p.add_argument("run_id")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("list", help="list stored runs")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("query", help="SQL over all runs' Parquet datasets (DuckDB)")
    p.add_argument(
        "sql", help='e.g. "SELECT run_id, round, individual_accuracy FROM round_metrics"'
    )
    p.add_argument("--results-dir")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--sandboxed", action="store_true", help="same restrictions as the API")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("export-parquet", help="(re)generate Parquet datasets for runs")
    p.add_argument("run_ids", nargs="*", help="default: all runs")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_export_parquet)

    p = sub.add_parser("smoke", help="deterministic mock experiment")
    p.add_argument("--results-dir", help="keep results here instead of a temp dir")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("doctor", help="check the local environment")
    p.add_argument("--base-url", default=None)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("serve", help="start the API server (localhost by default)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
