"""DuckDB analytical layer over the Parquet datasets of every stored run.

Two modes:

* ``connect(results_dir)`` (used by the API): the small analytical tables are loaded into an
  in-memory DuckDB and external access is then disabled and locked, so submitted SQL can only
  read experiment tables (not arbitrary files).
* ``connect(results_dir, direct=True)`` (used by the CLI): views read the Parquet files in place
  (including ``turn_text``), which scales to datasets larger than memory. Intended for the
  user's own shell.

Tables: ``runs``, ``turns``, ``question_rounds``, ``round_metrics``, ``edges``,
``agent_correlations`` (+ ``turn_text``
in direct mode). Every table has a ``run_id`` column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from project_c.storage.store import RunStore
from project_c.storage.tables import DATA_DIRNAME, SCHEMAS

ANALYTIC_TABLES = ("turns", "question_rounds", "round_metrics", "edges", "agent_correlations")
RUN_COLUMNS = [
    ("run_id", pa.string()),
    ("name", pa.string()),
    ("status", pa.string()),
    ("created_at", pa.string()),
    ("population_size", pa.int32()),
    ("topology", pa.string()),
    ("benchmark", pa.string()),
    ("rounds", pa.int32()),
    ("n_questions", pa.int32()),
    ("provider", pa.string()),
    ("condition", pa.string()),
    ("final_collective_accuracy", pa.float64()),
    ("final_individual_accuracy", pa.float64()),
    ("total_tokens", pa.int64()),
]


def _files(results_dir: Path, table: str) -> list[Path]:
    return sorted((results_dir / "runs").glob(f"*/{DATA_DIRNAME}/{table}.parquet"))


def _runs_table(store: RunStore) -> pa.Table:
    rows = [
        {
            "run_id": r["id"],
            **{k: r.get(k) for k, _ in RUN_COLUMNS if k not in ("run_id",)},
        }
        for r in store.list_runs()
    ]
    schema = pa.schema(RUN_COLUMNS)
    return pa.Table.from_pylist(rows, schema=schema) if rows else schema.empty_table()


def connect(results_dir: Path, direct: bool = False) -> duckdb.DuckDBPyConnection:
    results_dir = Path(results_dir)
    con = duckdb.connect(":memory:")
    con.register("runs", _runs_table(RunStore(results_dir)))
    tables = (*ANALYTIC_TABLES, "turn_text") if direct else ANALYTIC_TABLES
    for name in tables:
        files = _files(results_dir, name)
        if direct and files:
            listing = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
            con.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_parquet([{listing}], union_by_name=true)"
            )
        else:
            parts = [pq.read_table(f) for f in files]
            table = (
                pa.concat_tables(parts, promote_options="default")
                if parts
                else SCHEMAS[name].empty_table()
            )
            con.register(f"_{name}", table)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _{name}")
            con.unregister(f"_{name}")
    if not direct:
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
    return con


def query(results_dir: Path, sql: str, limit: int = 10_000, direct: bool = False) -> dict[str, Any]:
    con = connect(results_dir, direct=direct)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(limit + 1)
    finally:
        con.close()
    truncated = len(rows) > limit
    return {
        "columns": columns,
        "rows": [list(r) for r in rows[:limit]],
        "truncated": truncated,
    }


def describe(results_dir: Path) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {
        "runs": [{"name": n, "type": str(t)} for n, t in RUN_COLUMNS]
    }
    for name in ANALYTIC_TABLES:
        out[name] = [{"name": f.name, "type": str(f.type)} for f in SCHEMAS[name]]
    return out
