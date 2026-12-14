"""Experiment execution, persistence, serialisation and resumption."""

from __future__ import annotations

import asyncio

import pytest

from conftest import make_config
from project_c.experiments import ExperimentRunner, create_run, validate
from project_c.inference import MockProvider
from project_c.schemas.config import ExperimentConfig, TopologyConfig
from project_c.storage import RunStore


def digest(store: RunStore, run_id: str):
    return [
        (
            r.question_id,
            r.round,
            [(t.agent_id, t.answer, t.messages[-1]["content"]) for t in r.agents],
        )
        for r in store.read_rounds(run_id)
    ]


async def test_full_run_persists_everything(store):
    cfg = make_config()
    run_id = create_run(store, cfg)
    assert await ExperimentRunner(store, run_id).run() == "completed"

    run = store.get_run(run_id)
    assert run["status"] == "completed" and run["total_tokens"] > 0
    rd = store.run_dir(run_id)
    for name in ("config.json", "manifest.json", "questions.json", "trajectories.jsonl",
                 "events.jsonl", "metrics.json"):  # fmt: skip
        assert (rd / name).exists()
    manifest = store.read_manifest(run_id)
    assert manifest["adjacency"] and manifest["seeds"]["master"] == cfg.seed
    assert manifest["prompt_template_version"] == "v1"
    assert manifest["benchmark"]["revision"] == "synthetic-v1"
    assert manifest["sessions"][0]["status"] == "completed"
    rounds = store.read_rounds(run_id)
    assert len(rounds) == 4 * (cfg.dynamics.rounds + 1)  # questions x rounds
    turn = rounds[-1].agents[0]  # exact prompt, raw and parsed outputs stored separately
    assert turn.messages and turn.raw_text and turn.request_params["seed"] is not None


async def test_config_snapshot_round_trips_and_is_read_only(store):
    cfg = make_config()
    run_id = create_run(store, cfg)
    assert store.read_config(run_id) == cfg
    assert ExperimentConfig.model_validate_json(cfg.model_dump_json()) == cfg
    with pytest.raises(PermissionError):
        (store.run_dir(run_id) / "config.json").write_text("{}")


async def test_runs_are_never_overwritten_and_ids_are_unique(store):
    cfg = make_config()
    ids = {create_run(store, cfg) for _ in range(3)}
    assert len(ids) == 3
    assert len(store.list_runs()) == 3


async def test_mock_runs_are_deterministic(store):
    cfg = make_config()
    a, b = create_run(store, cfg), create_run(store, cfg)
    await ExperimentRunner(store, a).run()
    await ExperimentRunner(store, b).run()
    assert digest(store, a) == digest(store, b)


class CancelAfter(MockProvider):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n, self.count = n, 0

    async def generate(self, request):
        self.count += 1
        if self.count > self.n:
            raise asyncio.CancelledError
        return await super().generate(request)


async def test_cancel_then_resume_matches_uninterrupted_run(store):
    cfg = make_config()
    reference = create_run(store, cfg)
    await ExperimentRunner(store, reference).run()

    run_id = create_run(store, cfg)
    with pytest.raises(asyncio.CancelledError):
        await ExperimentRunner(store, run_id, CancelAfter(22)).run()
    assert store.get_run(run_id)["status"] == "cancelled"
    partial = store.read_rounds(run_id)
    assert 0 < len(partial) < len(store.read_rounds(reference))  # only whole rounds checkpointed

    assert await ExperimentRunner(store, run_id).run() == "completed"
    assert digest(store, run_id) == digest(store, reference)
    sessions = store.read_manifest(run_id)["sessions"]
    assert [s["status"] for s in sessions] == ["cancelled", "completed"]
    resumed = [e for e in store.read_events(run_id)[0] if e["type"] == "run_started"]
    assert [e["resumed"] for e in resumed] == [False, True]


async def test_resume_repairs_torn_final_line(store):
    cfg = make_config()
    run_id = create_run(store, cfg)
    with pytest.raises(asyncio.CancelledError):
        await ExperimentRunner(store, run_id, CancelAfter(10)).run()
    path = store.run_dir(run_id) / "trajectories.jsonl"
    n_before = len(store.read_rounds(run_id))
    with open(path, "a") as f:
        f.write('{"run_id": "torn", "quest')  # simulated crash mid-write
    assert await ExperimentRunner(store, run_id).run() == "completed"
    assert len(store.read_rounds(run_id)) == 4 * 3 and n_before >= 1


async def test_generation_errors_are_recorded_not_hidden(store):
    class Failing(MockProvider):
        async def generate(self, request):
            from project_c.inference import InferenceError

            raise InferenceError("boom")

    run_id = create_run(store, make_config())
    assert await ExperimentRunner(store, run_id, Failing()).run() == "completed"
    turn = store.read_rounds(run_id)[0].agents[0]
    assert turn.parse_status == "error" and turn.error == "boom" and turn.answer is None
    metrics = store.read_metrics(run_id)
    assert metrics["rounds"][0]["parser_coverage"] == 0.0
    assert any(e["type"] == "warning" for e in store.read_events(run_id)[0])


def test_validate_preview_and_estimates():
    v = validate(make_config())
    assert v["estimated_calls"] == 4 * 4 * 3
    assert len(v["agents"]) == 4 and v["diagnostics"]["n_edges"] == 4
    assert v["family_entropy_bits"] == pytest.approx(1.0)


def test_invalid_configs_rejected():
    with pytest.raises(ValueError):
        make_config(
            topology=TopologyConfig(type="custom", adjacency=[[0, 1], [1, 0]])
        )  # wrong size
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate({"population": {"models": []}})
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(
            {"population": {"models": [{"id": "x", "count": 1}]}, "bogus": 1}
        )


async def test_interrupted_runs_are_flagged_on_startup(store):
    run_id = create_run(store, make_config())
    store.set_status(run_id, "running")  # as if the previous process died
    assert store.mark_interrupted() == [run_id]
    assert store.get_run(run_id)["status"] == "interrupted"
