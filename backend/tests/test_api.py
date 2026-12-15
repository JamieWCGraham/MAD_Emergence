from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from project_c.api import create_app

CONFIG = {
    "name": "api-test",
    "seed": 5,
    "inference": {"provider": "mock", "max_concurrency": 4},
    "population": {"models": [{"id": "mock-a", "count": 2}, {"id": "mock-b", "count": 2}]},
    "topology": {"type": "fully_connected"},
    "dynamics": {"rounds": 2},
    "benchmark": {"name": "synthetic", "sample_size": 3},
}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "results")) as c:
        yield c


def wait_for(client, run_id, status="completed", timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/experiments/{run_id}").json()
        if run["status"] == status:
            return run
        time.sleep(0.05)
    raise AssertionError(f"run did not reach {status}: {run['status']}")


def test_discovery_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    registry_ids = [m["id"] for m in client.get("/models").json()["registry"]]
    assert "qwen3:4b" in registry_ids and "gemma3:4b" in registry_ids
    assert {b["name"] for b in client.get("/benchmarks").json()} == {
        "synthetic",
        "synthetic_hard",
        "mmlu_pro",
        "gsm8k",
        "custom",
    }
    assert {t["type"] for t in client.get("/topologies").json()} >= {"ring", "fully_connected"}


def test_validate_endpoint_returns_preview_and_rejects_bad_config(client):
    r = client.post("/experiments/validate", json=CONFIG)
    assert r.status_code == 200
    body = r.json()
    assert body["estimated_calls"] == 4 * 3 * 3 and len(body["adjacency"]) == 4
    bad = {**CONFIG, "population": {"models": [{"id": "mock-a", "count": 0}]}}
    assert client.post("/experiments/validate", json=bad).status_code == 422
    bad_custom = {**CONFIG, "topology": {"type": "custom", "adjacency": [[0, 1], [1, 0]]}}
    assert client.post("/experiments/validate", json=bad_custom).status_code == 422
    asym = {**CONFIG, "topology": {"type": "custom", "adjacency": [[0, 1, 0, 0]] * 4}}
    assert client.post("/experiments/validate", json=asym).status_code == 422


def test_prompts_endpoint_exposes_builtin_default(client):
    body = client.get("/prompts").json()
    assert body["version"] == "v1" and "ANSWER:" in body["system_prompt"]


def test_custom_system_prompts_in_preview_run_and_manifest(client):
    persona = "You are a contrarian. Finish with `ANSWER: <answer>`."
    cfg = {
        **CONFIG,
        "population": {
            "models": [
                {"id": "mock-a", "count": 2, "system_prompt": persona},
                {"id": "mock-a", "count": 2},  # same model, default prompt
            ]
        },
    }
    preview = client.post("/experiments/validate", json=cfg).json()
    assert [a["custom_system_prompt"] for a in preview["agents"]] == [True, True, False, False]
    assert preview["agents"][0]["system_prompt"] == persona and not preview["warnings"]

    run_id = client.post("/experiments", json=cfg).json()["id"]
    run = wait_for(client, run_id)
    assert run["model_composition"] == {"mock-a": 4}
    assert [a["system_prompt"] for a in run["manifest"]["population"]][0] == persona
    first = client.get(f"/experiments/{run_id}/trajectories", params={"round": 1}).json()
    by_agent = {t["agent_id"]: t for t in first["rounds"][0]["agents"]}
    assert by_agent["a0"]["messages"][0]["content"] == persona
    assert by_agent["a3"]["messages"][0]["content"] != persona


def test_validate_warns_when_custom_prompt_omits_answer_marker(client):
    cfg = {**CONFIG, "dynamics": {"rounds": 1, "system_prompt": "Just be nice."}}
    warnings = client.post("/experiments/validate", json=cfg).json()["warnings"]
    assert any("ANSWER:" in w for w in warnings)


def test_run_lifecycle_events_trajectories_metrics_export(client):
    r = client.post("/experiments", json=CONFIG)
    assert r.status_code == 201
    run_id = r.json()["id"]
    run = wait_for(client, run_id)
    assert run["manifest"]["adjacency"] and len(run["questions"]) == 3

    listing = client.get("/experiments").json()
    assert [x["id"] for x in listing] == [run_id] and listing[0]["model_composition"] == {
        "mock-a": 2, "mock-b": 2,
    }  # fmt: skip

    traj = client.get(f"/experiments/{run_id}/trajectories").json()
    assert len(traj["rounds"]) == 9
    one = client.get(
        f"/experiments/{run_id}/trajectories", params={"question_id": "syn-01", "round": 1}
    ).json()
    assert all(r["round"] == 1 for r in one["rounds"])

    metrics = client.get(f"/experiments/{run_id}/metrics").json()
    assert len(metrics["rounds"]) == 3 and "definitions" in metrics

    sse = client.get(f"/experiments/{run_id}/events")
    types = [
        line.removeprefix("event: ") for line in sse.text.splitlines() if line.startswith("event:")
    ]
    assert types[0] == "run_started" and "run_finished" in types and types[-1] == "end"
    replay = client.get(f"/experiments/{run_id}/events", params={"after": 5}).text
    assert "id: 5\n" not in replay and "id: 6\n" in replay

    exported = client.get(f"/experiments/{run_id}/export").json()
    assert len(exported["trajectories"]) == 9 and exported["manifest"]["run_id"] == run_id
    assert (
        len(
            client.get(
                f"/experiments/{run_id}/export", params={"format": "jsonl"}
            ).text.splitlines()
        )
        == 9
    )
    csv_lines = client.get(
        f"/experiments/{run_id}/export", params={"format": "csv"}
    ).text.splitlines()
    assert len(csv_lines) == 1 + 9 * 4
    assert client.get(f"/experiments/{run_id}/export", params={"format": "x"}).status_code == 422


def test_unknown_run_404_and_conflicts(client):
    assert client.get("/experiments/nope").status_code == 404
    run_id = client.post("/experiments", json=CONFIG).json()["id"]
    wait_for(client, run_id)
    assert client.post(f"/experiments/{run_id}/resume").status_code == 409  # completed
    assert client.post(f"/experiments/{run_id}/cancel").status_code == 409  # not running


def test_cancel_and_resume_over_http(tmp_path):
    from project_c.inference import MockProvider

    class Slow(MockProvider):
        async def generate(self, request):
            import asyncio

            await asyncio.sleep(0.05)
            return await super().generate(request)

    app = create_app(tmp_path / "results", provider_factory=lambda cfg: Slow())
    with TestClient(app) as client:
        cfg = {**CONFIG, "benchmark": {"name": "synthetic", "sample_size": 6}}
        run_id = client.post("/experiments", json=cfg).json()["id"]
        time.sleep(0.4)
        assert client.post(f"/experiments/{run_id}/cancel").status_code == 200
        assert client.get(f"/experiments/{run_id}").json()["status"] == "cancelled"
        assert client.post(f"/experiments/{run_id}/resume").status_code == 200
        done = wait_for(client, run_id, timeout=60)
        assert done["final_collective_accuracy"] is not None
        lines = [
            json.loads(x)
            for x in client.get(
                f"/experiments/{run_id}/export", params={"format": "jsonl"}
            ).text.splitlines()
        ]
        assert len(lines) == 6 * 3
