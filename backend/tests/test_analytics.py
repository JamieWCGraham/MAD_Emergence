"""Parquet datasets, the DuckDB analytical layer and portability of run directories."""

from __future__ import annotations

import io
import shutil
import zipfile

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from conftest import make_config
from project_c.api import create_app
from project_c.experiments import ExperimentRunner, create_run
from project_c.storage import RunStore, analytics
from project_c.storage.tables import data_dir, write_run_tables


async def _completed_run(store):
    run_id = create_run(store, make_config())
    await ExperimentRunner(store, run_id).run()
    return run_id


async def test_parquet_tables_written_and_consistent_with_jsonl(store):
    run_id = await _completed_run(store)
    d = data_dir(store, run_id)
    names = {p.name for p in d.glob("*.parquet")}
    assert names == {
        "turns.parquet", "turn_text.parquet", "question_rounds.parquet",
        "round_metrics.parquet", "edges.parquet", "agent_correlations.parquet",
    }  # fmt: skip
    turns = pq.read_table(d / "turns.parquet")
    assert turns.num_rows == sum(len(r.agents) for r in store.read_rounds(run_id)) == 48
    assert pq.read_table(d / "edges.parquet").num_rows == 8  # undirected ring of 4 = 8 arcs
    assert pq.read_table(d / "round_metrics.parquet").num_rows == 3


async def test_duckdb_queries_match_json_metrics(store):
    run_id = await _completed_run(store)
    metrics = store.read_metrics(run_id)
    res = analytics.query(
        store.root,
        "SELECT round, individual_accuracy FROM round_metrics WHERE run_id = ? ORDER BY round"
        .replace("?", f"'{run_id}'"),
    )  # fmt: skip
    got = {r[0]: r[1] for r in res["rows"]}
    for r in metrics["rounds"]:
        assert got[r["round"]] == pytest.approx(r["individual"]["accuracy"])
    joined = analytics.query(
        store.root,
        "SELECT count(*) FROM turns t JOIN runs r USING (run_id) WHERE r.status='completed'",
    )
    assert joined["rows"][0][0] == 48


async def test_api_sql_is_sandboxed_from_the_filesystem(store):
    await _completed_run(store)
    with pytest.raises(Exception):  # noqa: B017 - duckdb raises its own permission error
        analytics.query(store.root, "SELECT * FROM read_csv('/etc/passwd')")
    with pytest.raises(Exception):  # noqa: B017
        analytics.query(store.root, "SET enable_external_access=true")


async def test_results_directory_is_portable(store, tmp_path):
    run_id = await _completed_run(store)
    moved = tmp_path / "elsewhere" / "results"
    shutil.copytree(store.root, moved)
    shutil.rmtree(store.root)  # original location gone, e.g. laptop -> RunPod volume
    moved_store = RunStore(moved)
    assert moved_store.read_config(run_id).name == "test"
    assert len(moved_store.read_rounds(run_id)) == 12
    assert analytics.query(moved, "SELECT count(*) FROM turns")["rows"][0][0] == 48
    write_run_tables(moved_store, run_id)  # derived files can be regenerated anywhere
    direct = analytics.query(moved, "SELECT count(*) FROM turn_text", direct=True)
    assert direct["rows"][0][0] == 48


def test_api_endpoints_for_analytics_and_parquet_export(tmp_path):
    cfg = {
        "population": {"models": [{"id": "mock-a", "count": 2}]},
        "inference": {"provider": "mock"},
        "benchmark": {"name": "synthetic", "sample_size": 2},
        "dynamics": {"rounds": 1},
    }
    import time

    with TestClient(create_app(tmp_path / "r")) as c:
        run_id = c.post("/experiments", json=cfg).json()["id"]
        for _ in range(200):
            if c.get(f"/experiments/{run_id}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        resp = c.post("/analytics/query", json={"sql": "SELECT count(*) AS n FROM turns"})
        out = resp.json()
        assert resp.status_code == 200, out
        assert out["columns"] == ["n"] and out["rows"] == [[8]]
        assert c.post("/analytics/query", json={"sql": "SELEC nope"}).status_code == 422
        assert (
            c.post(
                "/analytics/query", json={"sql": "SELECT * FROM read_csv('/etc/passwd')"}
            ).status_code
            == 422
        )
        assert "round_metrics" in c.get("/analytics/tables").json()
        z = c.get(f"/experiments/{run_id}/export", params={"format": "parquet"})
        assert z.status_code == 200
        assert "turns.parquet" in zipfile.ZipFile(io.BytesIO(z.content)).namelist()
