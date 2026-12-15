"""Suites, run comparison (paired statistics, compute matching), history and raw exports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from conftest import make_config
from project_c.api.app import create_app
from project_c.cli import main as cli_main
from project_c.experiments import ExperimentRunner, create_run
from project_c.experiments.compare import compare_runs
from project_c.experiments.suite import expand_suite
from project_c.schemas.config import BenchmarkConfig, DynamicsConfig
from project_c.storage import RunStore
from project_c.storage.export import CSV_COLUMNS, comparison_csv, export_run

SUITE = {
    "name": "t",
    "reference": "debate",
    "base": {
        "seed": 5,
        "inference": {"provider": "mock", "max_concurrency": 8},
        "population": {"models": [{"id": "mock-a", "count": 2}, {"id": "mock-b", "count": 2}]},
        "topology": {"type": "fully_connected"},
        "dynamics": {"condition": "debate", "rounds": 2, "temperature": 0.7},
        "benchmark": {"name": "synthetic", "sample_size": 12},
    },
    "variants": [
        {"name": "debate", "set": {}},
        {"name": "private", "set": {"dynamics.condition": "private_revision"}},
        {"name": "matched", "set": {"dynamics.condition": "independent_matched"}},
        {"name": "matched_big", "set": {"dynamics.condition": "independent_matched", "dynamics.rounds": 8}},
        {"name": "single", "set": {"dynamics.condition": "independent", "dynamics.rounds": 0}},
    ],
}  # fmt: skip


@pytest.fixture
async def suite_runs(store, tmp_path) -> dict[str, str]:
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(SUITE))
    _, variants = expand_suite(path)
    ids = {}
    for name, cfg in variants:
        ids[name] = create_run(store, cfg)
        assert await ExperimentRunner(store, ids[name]).run() == "completed"
    return ids


# ---- suites -------------------------------------------------------------------------------------
def test_suite_expansion_applies_dotted_overrides_and_names_variants(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(SUITE))
    info, variants = expand_suite(path)
    assert info["reference"] == "debate" and [n for n, _ in variants][:2] == ["debate", "private"]
    cfgs = dict(variants)
    assert (
        cfgs["private"].name == "t/private"
        and cfgs["private"].dynamics.condition == "private_revision"
    )
    assert cfgs["matched_big"].dynamics.rounds == 8 and cfgs["debate"].dynamics.rounds == 2
    assert cfgs["single"].dynamics.condition == "independent"
    # everything not overridden is identical, so variants are controlled
    base = cfgs["debate"].model_dump(exclude={"name", "dynamics"})
    assert all(c.model_dump(exclude={"name", "dynamics"}) == base for c in cfgs.values())


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(base_file="x.yaml"), "exactly one"),
        (lambda d: d.update(variants=[]), "at least one variant"),
        (lambda d: d["variants"].append({"name": "debate"}), "unique"),
        (lambda d: d.update(reference="nope"), "reference"),
        (lambda d: d.update(bogus=1), "unknown suite keys"),
    ],
)
def test_suite_validation(tmp_path, mutate, message):
    doc = json.loads(json.dumps(SUITE))
    mutate(doc)
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match=message):
        expand_suite(path)


def test_invalid_variant_config_is_rejected_at_expansion(tmp_path):
    doc = json.loads(json.dumps(SUITE))
    doc["variants"][4]["set"] = {"dynamics.condition": "independent", "dynamics.rounds": 2}
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="rounds = 0"):
        expand_suite(path)


def test_shipped_suites_and_experiment_configs_all_validate():
    root = Path(__file__).resolve().parents[2] / "configs"
    from project_c.experiments.setup import validate

    for path in sorted((root / "suites").glob("*.yaml")):
        _, variants = expand_suite(path)
        assert len(variants) >= 4, path
        for _, cfg in variants:
            assert validate(cfg)["valid"] is True
    for path in sorted((root / "experiments").glob("*.yaml")):
        from project_c.cli import load_config

        validate(load_config(path))


# ---- comparison ------------------------------------------------------------------------------------
async def test_compare_reports_paired_stats_and_compute_matched_points(store, suite_runs):
    ids = suite_runs
    out = compare_runs(store, list(ids.values()), ids["debate"])
    assert (
        out["reference"] == ids["debate"]
        and out["n_shared_questions"] == 12
        and out["warnings"] == []
    )
    by = {r["id"]: r for r in out["runs"]}
    ref = by[ids["debate"]]
    assert "vs_reference" not in ref and ref["calls_vs_reference"] == 1.0
    # equal call budgets by construction
    assert (
        by[ids["private"]]["total_calls"]
        == by[ids["matched"]]["total_calls"]
        == ref["total_calls"]
        == 144
    )
    for name in ("private", "matched", "matched_big", "single"):
        vs = by[ids[name]]["vs_reference"]
        d = vs["difference"]
        assert d["n_questions"] == 12 and d["method"] == "question_bootstrap_percentile"
        assert vs["mcnemar"]["n_pairs"] == 12
        assert 0.0 <= vs["mcnemar"]["p_value"] <= 1.0
        assert d["estimate"] == pytest.approx(vs["accuracy_a"] - vs["accuracy_b"])
    # call-matched independent sampling: the matched-on-calls point IS the run's final round
    cm = by[ids["matched"]]["compute_matched"]
    assert cm["calls"]["round"] == 2 and cm["calls"]["budget_ratio"] == 1.0
    assert cm["calls"]["samples_per_agent"] == 3 and cm["calls"]["under_budget"] is False
    # the 3x run has rounds beyond the budget: matching picks the largest prefix that fits
    big = by[ids["matched_big"]]["compute_matched"]
    assert big["calls"]["round"] == 2 and big["calls"]["cumulative_calls"] == 144
    assert big["tokens"]["cumulative_tokens"] <= ref["total_tokens"]
    nxt = [p for p in by[ids["matched_big"]]["series"] if p["round"] == big["tokens"]["round"] + 1][
        0
    ]
    assert nxt["cumulative_tokens"] > ref["total_tokens"]  # one more sample would overspend
    # independent run is UNDER budget (1 of 3 samples): flagged
    single = by[ids["single"]]["compute_matched"]["calls"]
    assert single["samples_per_agent"] == 1 and single["under_budget"] is True
    # token accounting is never inferred from calls
    assert by[ids["matched"]]["tokens_vs_reference"] != by[ids["matched"]]["calls_vs_reference"]
    # gain of the final vote over the same run's own round-0 vote, paired on questions
    assert "gain_over_round0" in ref and ref["gain_over_round0"]["mcnemar"]["n_pairs"] == 12


async def test_compare_is_deterministic_and_symmetric_in_sign(store, suite_runs):
    ids = list(suite_runs.values())
    a = compare_runs(store, ids, ids[0])
    assert a == compare_runs(store, ids, ids[0])
    ab = compare_runs(store, [ids[0], ids[1]], ids[0])["runs"][1]["vs_reference"]
    ba = compare_runs(store, [ids[0], ids[1]], ids[1])["runs"][0]["vs_reference"]
    assert ab["difference"]["estimate"] == pytest.approx(-ba["difference"]["estimate"])
    assert ab["mcnemar"]["p_value"] == pytest.approx(ba["mcnemar"]["p_value"])
    assert ab["mcnemar"]["a_only_correct"] == ba["mcnemar"]["b_only_correct"]


async def test_compare_warns_about_different_questions_and_never_pairs_different_benchmarks(store):
    base = make_config(seed=1)
    a = create_run(store, base)
    b = create_run(store, base.model_copy(update={"seed": 2}))  # different 4-question sample
    c = create_run(
        store, make_config(benchmark=BenchmarkConfig(name="synthetic_hard", sample_size=4))
    )
    for rid in (a, b, c):
        await ExperimentRunner(store, rid).run()
    out = compare_runs(store, [a, b, c], a)
    text = " ".join(out["warnings"])
    assert f"{b} was run on a different question set" in text
    assert f"{c} uses a different benchmark" in text
    by = {r["id"]: r for r in out["runs"]}
    assert "vs_reference" in by[b] and "vs_reference" not in by[c]


async def test_compare_input_validation(store, suite_runs):
    ids = list(suite_runs.values())
    with pytest.raises(ValueError, match="unique"):
        compare_runs(store, [ids[0], ids[0]])
    with pytest.raises(ValueError, match="reference"):
        compare_runs(store, ids[:2], "20990101-000000-abcdef")
    with pytest.raises(KeyError):
        compare_runs(store, ["nope"])


async def test_comparison_works_for_runs_written_before_milestone_2(store):
    """metrics.json from Milestone 1 lacks CIs and the headline: it is recomputed, not trusted."""
    rid = create_run(store, make_config())
    await ExperimentRunner(store, rid).run()
    path = store.run_dir(rid) / "metrics.json"
    old = json.loads(path.read_text())
    for r in old["rounds"]:
        r.pop("ci")
    old.pop("headline")
    path.write_text(json.dumps(old))
    out = compare_runs(store, [rid])
    assert out["runs"][0]["headline"]["ci"]["n_questions"] == 4


# ---- history / API ------------------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(results_dir=tmp_path / "res")) as c:
        yield c


def test_history_lists_condition_and_summary_with_intervals_and_compare_endpoint(client):
    ids = {}
    for cond, rounds in (("debate", 2), ("independent_matched", 2)):
        cfg = make_config(dynamics=DynamicsConfig(condition=cond, rounds=rounds))
        r = client.post("/experiments", json=cfg.model_dump(mode="json"))
        assert r.status_code == 201, r.text
        ids[cond] = r.json()["id"]
    import time

    deadline = time.time() + 30
    while time.time() < deadline and any(
        client.get(f"/experiments/{i}").json()["status"] != "completed" for i in ids.values()
    ):
        time.sleep(0.05)
    runs = {r["id"]: r for r in client.get("/experiments").json()}
    for cond, rid in ids.items():
        run = runs[rid]
        assert run["condition"] == cond and run["status"] == "completed"
        s = run["summary"]
        assert s["headline"]["value"] == run["final_collective_accuracy"]
        assert s["headline"]["metric"] == (
            "pooled_vote_accuracy" if cond != "debate" else "collective_accuracy"
        )
        assert run["final_individual_accuracy"] is not None and s["total_calls"] == 48
    assert {c["name"] for c in client.get("/conditions").json()} == {
        "debate", "independent", "independent_matched", "private_revision",
    }  # fmt: skip

    q = ",".join(ids.values())
    cmp = client.get("/compare", params={"ids": q, "reference": ids["debate"]})
    assert cmp.status_code == 200 and cmp.json()["reference"] == ids["debate"]
    assert len(cmp.json()["runs"]) == 2 and "compute_matched" in cmp.json()["runs"][1]
    csv_resp = client.get("/compare", params={"ids": q, "format": "csv"})
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 6 and {r["condition"] for r in rows} == set(ids)
    assert client.get("/compare", params={"ids": "nope"}).status_code == 404
    assert client.get("/compare", params={"ids": q, "reference": "x"}).status_code == 422
    assert client.get("/compare", params={"ids": q, "format": "xml"}).status_code == 422


def test_existing_database_is_migrated_in_place(tmp_path):
    """A Milestone 1 index.sqlite (no condition/summary columns) keeps working."""
    import sqlite3

    root = tmp_path / "old"
    (root / "runs").mkdir(parents=True)
    db = sqlite3.connect(root / "index.sqlite")
    db.execute(
        "CREATE TABLE runs (id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, population_size INTEGER,"
        " model_composition TEXT, topology TEXT, benchmark TEXT, rounds INTEGER, n_questions INTEGER,"
        " provider TEXT, final_collective_accuracy REAL, total_tokens INTEGER, error TEXT,"
        " config_json TEXT NOT NULL)"
    )
    db.execute(
        "INSERT INTO runs VALUES ('old1','legacy','completed','t','t',4,'{}','ring','synthetic',2,6,"
        "'mock',0.5,100,NULL,?)",
        (json.dumps(make_config().model_dump(mode="json")),),
    )
    db.commit()
    db.close()
    store = RunStore(root)
    run = store.get_run("old1")
    assert run["condition"] == "debate" and run["summary"] is None
    assert run["final_collective_accuracy"] == 0.5
    new = create_run(store, make_config(dynamics=DynamicsConfig(condition="private_revision")))
    assert store.get_run(new)["condition"] == "private_revision" and len(store.list_runs()) == 2


# ---- exports -------------------------------------------------------------------------------------------
async def test_csv_export_has_every_column_and_one_row_per_response(store):
    rid = create_run(store, make_config(dynamics=DynamicsConfig(condition="private_revision")))
    await ExperimentRunner(store, rid).run()
    out = export_run(store, rid, "csv")
    rows = list(csv.DictReader(io.StringIO(out.body.decode())))
    assert list(rows[0]) == CSV_COLUMNS and len(rows) == 4 * 4 * 3
    assert {r["condition"] for r in rows} == {"private_revision"}
    assert all(r["ground_truth"] for r in rows) and all(r["seed"] for r in rows)
    # the original columns keep their original order (appended columns come last)
    assert CSV_COLUMNS[:5] == ["question_id", "round", "agent_id", "model", "family"]


async def test_bundle_is_self_describing_checksummed_and_loadable(store, tmp_path):
    rid = create_run(store, make_config())
    await ExperimentRunner(store, rid).run()
    body = export_run(store, rid, "bundle").body
    zf = zipfile.ZipFile(io.BytesIO(body))
    names = {n.split("/", 1)[1] for n in zf.namelist()}
    assert {
        "config.json", "manifest.json", "questions.json", "trajectories.jsonl", "events.jsonl",
        "metrics.json", "results.csv", "SHA256SUMS", "README.txt", "data/turns.parquet",
        "data/round_metrics.parquet", "data/agent_correlations.parquet",
    } <= names  # fmt: skip
    for line in zf.read(f"{rid}/SHA256SUMS").decode().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256(zf.read(f"{rid}/{name}")).hexdigest() == digest
    # the trajectory inside is byte-identical to the source of truth
    assert (
        zf.read(f"{rid}/trajectories.jsonl")
        == (store.run_dir(rid) / "trajectories.jsonl").read_bytes()
    )
    # the bundle can be unpacked into another results directory and used as a run
    other = tmp_path / "other" / "runs"
    other.mkdir(parents=True)
    zf.extractall(other)
    cfg = json.loads((other / rid / "config.json").read_text())
    assert cfg["seed"] == make_config().seed
    assert not any("api_key" in n for n in zf.namelist())


async def test_exports_never_contain_secrets(store, monkeypatch):
    monkeypatch.setenv("SECRET_KEY_VAR", "sk-super-secret-value")
    cfg = make_config()
    cfg = cfg.model_copy(
        update={"inference": cfg.inference.model_copy(update={"api_key": "sk-super-secret-value"})}
    )
    rid = create_run(store, cfg)
    await ExperimentRunner(store, rid).run()
    for fmt in ("json", "jsonl", "csv", "bundle"):
        out = export_run(store, rid, fmt)
        blob = out.body
        if fmt == "bundle":
            z = zipfile.ZipFile(io.BytesIO(blob))
            blob = b"".join(z.read(n) for n in z.namelist())
        assert b"sk-super-secret-value" not in blob, fmt


async def test_export_validation_and_active_run_guard(store):
    rid = create_run(store, make_config())
    with pytest.raises(ValueError, match="format must be"):
        export_run(store, rid, "xml")
    from project_c.storage.export import RunStillActive

    with pytest.raises(RunStillActive):
        export_run(store, rid, "bundle", active=True)
    with pytest.raises(KeyError):
        export_run(store, "nope", "json")


async def test_comparison_csv_flattens_series_with_intervals(store, suite_runs):
    out = compare_runs(store, list(suite_runs.values()), suite_runs["debate"])
    rows = list(csv.DictReader(io.StringIO(comparison_csv(out))))
    assert len(rows) == sum(len(r["series"]) for r in out["runs"])
    first = rows[0]
    assert (
        float(first["individual_accuracy_lo"])
        <= float(first["individual_accuracy"])
        <= float(first["individual_accuracy_hi"])
    )


# ---- CLI ----------------------------------------------------------------------------------------------------
def test_cli_suite_compare_export_and_freeze(tmp_path, capsys):
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(SUITE))
    res = str(tmp_path / "res")
    assert cli_main(["suite", str(suite), "--dry-run", "--results-dir", res]) == 0
    assert cli_main(["suite", str(suite), "--only", "debate,matched", "--results-dir", res]) == 0
    out = capsys.readouterr().out
    assert "Comparison (reference:" in out and "matched on calls" in out and "McNemar" in out
    ids = [r["id"] for r in RunStore(Path(res)).list_runs()]
    assert len(ids) == 2
    csv_path, json_path = tmp_path / "c.csv", tmp_path / "c.json"
    assert (
        cli_main(
            [
                "compare",
                *ids,
                "--results-dir",
                res,
                "--csv",
                str(csv_path),
                "--json",
                str(json_path),
            ]
        )
        == 0
    )
    assert csv_path.exists() and json.loads(json_path.read_text())["runs"]
    bundle = tmp_path / "b.zip"
    assert cli_main(["export", ids[0], "--results-dir", res, "--out", str(bundle)]) == 0
    assert zipfile.is_zipfile(bundle)
    frozen = tmp_path / "frozen.yaml"
    assert cli_main(["freeze", ids[0], "--results-dir", res, "--out", str(frozen)]) == 0
    text = frozen.read_text()
    assert (
        text.startswith("# Frozen from run")
        and "question_ids" in text
        and "sample_size" not in text
    )
