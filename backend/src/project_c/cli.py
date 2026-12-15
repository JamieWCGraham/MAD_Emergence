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
    print(f"\nRun {run_id}  [{run['status']}]  {run['name']}  ({run['condition']})")
    if not metrics:
        return
    pooled = metrics.get("condition") in ("independent", "independent_matched")
    print(
        "round  indiv.acc  "
        + ("pooled-vote" if pooled else "collective ")
        + "  entropy(bits)  consensus  err.cons.  corr.  corrupt."
    )
    for r in metrics["rounds"]:
        t = r["transitions"] or {}
        vote = (r["pooled_vote"] or {}).get("accuracy") if pooled else r["collective"]["accuracy"]
        print(
            f"{r['round']:>5}  {_fmt(r['individual']['accuracy'], True):>9}  "
            f"{_fmt(vote, True):>11}  "
            f"{_fmt(r['mean_answer_entropy']):>13}  "
            f"{_fmt(r['mean_consensus'], True):>9}  "
            f"{_fmt(r['erroneous_consensus']['frequency'], True):>9}  "
            f"{_fmt(t.get('p_correction'), True):>5}  {_fmt(t.get('p_corruption'), True):>8}"
        )
    print(f"calls: {metrics['total_calls']}  tokens: {metrics['total_tokens']}")
    head = metrics.get("headline")
    if head and head["value"] is not None:
        ci = head["ci"]
        interval = (
            f"  {ci['level']:.0%} CI [{ci['lo'] * 100:.1f}%, {ci['hi'] * 100:.1f}%]"
            f" (question bootstrap, n={ci['n_questions']})"
            if ci["lo"] is not None
            else f"  (no CI: {ci['reason']})"
        )
        print(f"final {head['metric'].replace('_', ' ')}: {head['value'] * 100:.1f}%{interval}")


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


def _store(args: argparse.Namespace) -> RunStore:
    return RunStore(Path(args.results_dir) if args.results_dir else results_dir())


def _pct_ci(ci: dict[str, Any] | None) -> str:
    if not ci or ci.get("lo") is None:
        return "no CI"
    return f"[{ci['lo'] * 100:.1f}, {ci['hi'] * 100:.1f}]"


def print_comparison(payload: dict[str, Any]) -> None:
    ref = payload["reference"]
    print(f"\nComparison (reference: {ref}; {payload['n_shared_questions']} shared questions)")
    print(
        f"{'run':<34} {'condition':<20} {'headline acc':>12} {'95% CI':>16} {'indiv.':>7} "
        f"{'calls':>8} {'tokens':>10} {'tok/ref':>8} {'delta vs ref [CI]':>26} {'McNemar p':>10}"
    )
    for r in payload["runs"]:
        head = r["headline"] or {}
        d = r.get("vs_reference")
        diff = ""
        pval = ""
        if d:
            dd = d["difference"]
            diff = f"{dd['estimate'] * 100:+.1f} {_pct_ci(dd).replace('no CI', 'no CI')}"
            pval = f"{d['mcnemar']['p_value']:.3g}"
        mark = " *" if r["id"] == ref else ""
        ind = (r["final_individual"] or {}).get("accuracy")
        print(
            f"{(r['name'] + mark)[:34]:<34} {r['condition']:<20} "
            f"{_fmt(head.get('value'), True):>12} {_pct_ci(head.get('ci')):>16} "
            f"{_fmt(ind, True):>7} {r['total_calls']:>8} {r['total_tokens']:>10} "
            f"{(r['tokens_vs_reference'] or 0):>8.2f} {diff:>26} {pval:>10}"
        )
        cm = r.get("compute_matched")
        if cm:
            for key in ("calls", "tokens"):
                pt = cm[key]
                if "accuracy" in pt:
                    print(
                        f"    matched on {key}: {pt['samples_per_agent']} samples/agent, "
                        f"{_fmt(pt['accuracy'], True).strip()} {_pct_ci(pt['ci'])} "
                        f"(budget ratio {pt['budget_ratio']:.2f})"
                        + (
                            "  UNDER BUDGET: raise dynamics.rounds to match"
                            if pt.get("under_budget")
                            else ""
                        )
                    )
                else:
                    print(f"    matched on {key}: {pt['reason']}")
    for w in payload["warnings"]:
        print(f"warning: {w}")


def cmd_compare(args: argparse.Namespace) -> int:
    from project_c.experiments.compare import compare_runs
    from project_c.storage.export import comparison_csv

    payload = compare_runs(_store(args), args.run_ids, args.reference)
    print_comparison(payload)
    if args.csv:
        Path(args.csv).write_text(comparison_csv(payload))
        print(f"\nwrote {args.csv}")
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from project_c.storage.export import export_run

    out = export_run(_store(args), args.run_id, args.format)
    target = Path(args.out) if args.out else Path(out.filename)
    target.write_bytes(out.body)
    print(f"wrote {target} ({len(out.body):,} bytes)")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    """Write a config that reproduces a run's exact questions on any machine/Python version."""
    from project_c.experiments.setup import config_hash

    store = _store(args)
    config = store.read_config(args.run_id)
    manifest = store.read_manifest(args.run_id)
    data = config.model_dump(mode="json", exclude_none=True)
    if config.benchmark.name != "custom":
        data["benchmark"].pop("sample_size", None)
        data["benchmark"]["question_ids"] = manifest["benchmark"]["question_ids"]
    header = (
        f"# Frozen from run {args.run_id} (config {config_hash(config)[:19]}).\n"
        "# benchmark.question_ids pins the exact questions; re-running reproduces the design.\n"
    )
    text = header + yaml.safe_dump(data, sort_keys=False)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    from project_c.experiments.compare import compare_runs
    from project_c.experiments.suite import expand_suite

    info, variants = expand_suite(Path(args.suite))
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {n for n, _ in variants}
        if unknown:
            raise SystemExit(f"unknown variants: {sorted(unknown)}")
        variants = [(n, c) for n, c in variants if n in wanted]
    if args.dry_run:
        for name, cfg in variants:
            p = validate(cfg)
            print(
                f"{name:<24} condition={p['condition']:<20} calls={p['estimated_calls']:>8} "
                f"questions={p['n_questions']}"
            )
            for w in p["warnings"]:
                print(f"    warning: {w}")
        return 0
    store = _store(args)
    ids: dict[str, str] = {}
    failed = False
    for name, cfg in variants:
        run_id = create_run(store, cfg)
        print(f"\n== {name}: run {run_id}")
        status = asyncio.run(ExperimentRunner(store, run_id).run())
        print_summary(store, run_id)
        ids[name] = run_id
        failed |= status != "completed"
    if failed:
        print("\nsome variants did not complete; comparison skipped (use `project-c resume`)")
        return 1
    ref = ids.get(info["reference"]) or next(iter(ids.values()))
    payload = compare_runs(store, list(ids.values()), ref)
    print_comparison(payload)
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

    kind = args.provider
    wanted = args.model or [m["id"] for m in load_registry() if kind in m.get("providers", [])]
    provider = make_provider(InferenceConfig(provider=kind, base_url=args.base_url))

    async def probe() -> dict[str, Any]:
        try:
            return await provider.health(wanted)
        finally:
            await provider.aclose()

    report = asyncio.run(probe())
    _check(f"{kind} endpoint", report["available"],
           provider.base_url if report["available"] else report.get("detail", ""),
           required=False)  # fmt: skip
    if report["available"]:
        print(f"       available models: {', '.join(report['models']) or '(none)'}")
        for m in wanted:
            if m in report["missing_models"]:
                hint = f"run: ollama pull {m}" if kind == "ollama" else "not served by the endpoint"
                _check(f"model {m}", False, f"missing; {hint}", required=False)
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

    p = sub.add_parser("compare", help="compare runs: CIs, paired differences, matched compute")
    p.add_argument("run_ids", nargs="+")
    p.add_argument("--reference", help="reference run id (default: the first)")
    p.add_argument("--csv", help="write one row per (run, round) to this file")
    p.add_argument("--json", help="write the full comparison payload to this file")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("export", help="export a run's raw results")
    p.add_argument("run_id")
    p.add_argument(
        "--format", choices=["json", "jsonl", "csv", "parquet", "bundle"], default="bundle"
    )
    p.add_argument("--out", help="output path (default: ./<run_id>.<ext>)")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("freeze", help="write a config pinned to a run's exact question ids")
    p.add_argument("run_id")
    p.add_argument("--out")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("suite", help="run a suite of controlled variants and compare them")
    p.add_argument("suite", help="suite YAML (see configs/suites/)")
    p.add_argument("--only", help="comma-separated variant names")
    p.add_argument("--dry-run", action="store_true", help="validate and print call estimates")
    p.add_argument("--results-dir")
    p.set_defaults(func=cmd_suite)

    from project_c.launcher import add_up_parser

    add_up_parser(sub)

    p = sub.add_parser("smoke", help="deterministic mock experiment")
    p.add_argument("--results-dir", help="keep results here instead of a temp dir")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("doctor", help="check the local environment and an inference endpoint")
    p.add_argument("--provider", choices=["ollama", "vllm"], default="ollama")
    p.add_argument("--base-url", default=None)
    p.add_argument("--model", action="append", help="model id to probe (repeatable)")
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
