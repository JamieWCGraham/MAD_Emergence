"""Reproducibility: deterministic sampling, pinned questions, resume guard, paired controls."""

from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from conftest import make_config
from project_c.cli import load_config
from project_c.cli import main as cli_main
from project_c.experiments import ExperimentRunner, create_run
from project_c.experiments.setup import config_hash
from project_c.metrics import compute_run_metrics
from project_c.schemas.config import BenchmarkConfig, DynamicsConfig
from test_runs import CancelAfter, digest


async def test_same_config_same_seed_is_bit_identical_for_every_condition(store):
    for cond in ("debate", "private_revision", "independent_matched", "independent"):
        rounds = 0 if cond == "independent" else 2
        cfg = make_config(dynamics=DynamicsConfig(condition=cond, rounds=rounds))
        a, b = create_run(store, cfg), create_run(store, cfg)
        await ExperimentRunner(store, a).run()
        await ExperimentRunner(store, b).run()
        assert digest(store, a) == digest(store, b), cond
        assert store.read_manifest(a)["config_hash"] == store.read_manifest(b)["config_hash"]
        ma = json.dumps(
            compute_run_metrics(cfg, store.read_questions(a), store.read_rounds(a)), sort_keys=True
        )
        mb = json.dumps(
            compute_run_metrics(cfg, store.read_questions(b), store.read_rounds(b)), sort_keys=True
        )
        assert ma == mb, cond  # bootstrap intervals are seeded too


async def test_different_seed_samples_different_questions_and_hash_changes(store):
    a = create_run(store, make_config(seed=1))
    b = create_run(store, make_config(seed=2))
    assert [q["id"] for q in store.read_questions(a)] != [q["id"] for q in store.read_questions(b)]
    assert store.read_manifest(a)["config_hash"] != store.read_manifest(b)["config_hash"]
    assert config_hash(make_config(seed=1)) == config_hash(make_config(seed=1))


async def test_condition_changes_the_hash_but_not_the_questions_or_round_zero(store):
    base = make_config(dynamics=DynamicsConfig(condition="debate", rounds=2))
    ctrl = make_config(dynamics=DynamicsConfig(condition="independent_matched", rounds=2))
    a, b = create_run(store, base), create_run(store, ctrl)
    assert config_hash(base) != config_hash(ctrl)
    assert [q["id"] for q in store.read_questions(a)] == [q["id"] for q in store.read_questions(b)]
    await ExperimentRunner(store, a).run()
    await ExperimentRunner(store, b).run()
    r0 = lambda rid: [  # noqa: E731
        (r.question_id, [(t.agent_id, t.answer, t.messages) for t in r.agents])
        for r in store.read_rounds(rid) if r.round == 0
    ]  # fmt: skip
    assert r0(a) == r0(b)  # paired design: identical prompts, seeds and samples at round 0


async def test_freeze_pins_questions_and_the_frozen_config_reproduces_the_run(
    store, tmp_path, capsys
):
    cfg = make_config(benchmark=BenchmarkConfig(name="synthetic", sample_size=5), seed=9)
    rid = create_run(store, cfg)
    await ExperimentRunner(store, rid).run()
    out = tmp_path / "frozen.yaml"
    assert cli_main(["freeze", rid, "--results-dir", str(store.root), "--out", str(out)]) == 0
    frozen = load_config(out)
    assert frozen.benchmark.sample_size is None or frozen.benchmark.question_ids
    assert frozen.benchmark.question_ids == [q["id"] for q in store.read_questions(rid)]
    # a *different* seed would sample other questions, but the pin wins
    frozen2 = frozen.model_copy(update={"seed": 10})
    other = create_run(store, frozen2)
    assert [q["id"] for q in store.read_questions(other)] == frozen.benchmark.question_ids
    again = create_run(store, frozen)
    await ExperimentRunner(store, again).run()
    assert digest(store, again) == digest(store, rid)
    assert yaml.safe_load(out.read_text())["seed"] == 9


def test_unknown_question_ids_are_rejected_loudly():
    with pytest.raises(ValueError, match="question_ids"):
        create_run_cfg = make_config(
            benchmark=BenchmarkConfig(name="synthetic", question_ids=["synthetic-nope"])
        )
        from project_c.experiments.setup import prepare

        prepare(create_run_cfg)


async def test_resume_refuses_to_continue_on_a_different_question_sample(store):
    cfg = make_config()
    rid = create_run(store, cfg)
    with pytest.raises(asyncio.CancelledError):
        await ExperimentRunner(store, rid, CancelAfter(10)).run()
    path = store.run_dir(rid) / "questions.json"
    qs = json.loads(path.read_text())
    qs[0]["id"] = "something-else"
    path.write_text(json.dumps(qs))
    with pytest.raises((ValueError, RuntimeError), match="different questions"):
        await ExperimentRunner(store, rid).run()
    assert store.get_run(rid)["status"] == "failed"
    assert "refusing to continue" in store.get_run(rid)["error"]


async def test_metrics_are_recomputable_from_raw_trajectories_alone(store):
    """The summary is derived data: deleting it and recomputing from the JSONL gives the same."""
    cfg = make_config()
    rid = create_run(store, cfg)
    await ExperimentRunner(store, rid).run()
    original = json.loads((store.run_dir(rid) / "metrics.json").read_text())
    recomputed = compute_run_metrics(cfg, store.read_questions(rid), store.read_rounds(rid))
    assert json.loads(json.dumps(recomputed)) == original
