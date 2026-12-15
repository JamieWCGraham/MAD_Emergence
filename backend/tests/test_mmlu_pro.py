"""MMLU-Pro adapter and multiple-choice answer handling (offline: uses a tiny fake parquet)."""

from __future__ import annotations

import asyncio

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import make_config
from project_c.agents import build_population
from project_c.benchmarks import load_benchmark
from project_c.benchmarks import mmlu_pro as mp
from project_c.dynamics.synchronous import commit_round, run_round
from project_c.evaluation import answers_match, extract_answer, normalize_choice
from project_c.inference import InferenceProvider, InferenceResponse
from project_c.schemas.config import BenchmarkConfig, ModelSpec, PopulationConfig
from project_c.topology import build_adjacency


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("B", "B"), ("(B)", "B"), ("B.", "B"), ("**D**", "D"), ("B) the second", "B"),
        ("Option C", "C"), ("\\boxed{E}", "E"), ("j", "J"), ("a", "A"),
        ("K", None), ("Paris", None), ("A cat", None), ("I think B", None),
        ("a good one", None), ("", None),
    ],
)  # fmt: skip
def test_normalize_choice(raw, expected):
    assert normalize_choice(raw) == expected


def test_choice_extraction_and_matching():
    ext = extract_answer("Because...\nANSWER: (c)", "choice")
    assert ext.status == "ok" and ext.answer == "C" and ext.answer_raw == "(c)"
    # content instead of a letter is a parse failure, not a wrong answer
    assert extract_answer("ANSWER: Paris", "choice").status == "parse_failure"
    assert answers_match("B", "B", "choice") is True
    assert answers_match("B", "b", "choice") is True
    assert answers_match("A", "B", "choice") is False
    assert answers_match(None, "B", "choice") is None


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    rows = [
        {
            "question_id": i,
            "question": f"Question number {i}?",
            "options": [f"opt{i}{k}" for k in range(4 if i % 2 else 10)] + (["N/A"] * 2 if i == 3 else []),
            "answer": "ABCD"[i % 4],
            "answer_index": i % 4,
            "cot_content": "SECRET-COT",
            "category": ["law", "math"][i % 2],
            "src": "unit",
        }
        for i in range(20)
    ]  # fmt: skip
    path = tmp_path / "t.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setitem(mp.SPLIT_FILES, "test", ("x", len(rows)))
    monkeypatch.setattr(mp.MMLUProBenchmark, "_local_path", lambda self, split: path)
    return rows


def test_adapter_builds_choice_items_without_leaking_answers(fake_dataset):
    items = load_benchmark(BenchmarkConfig(name="mmlu_pro"), seed=1)
    assert len(items) == 20 and all(i.answer_format == "choice" for i in items)
    it = items[3]
    assert it.ground_truth == "D" and it.difficulty == {
        "category": "math",
        "src": "unit",
        "n_options": 4,
    }
    assert "N/A" not in it.text and "D. opt33" in it.text and "A-D" in it.text
    assert it.dataset_revision == f"{mp.DATASET}@{mp.REVISION[:12]}"
    assert all("SECRET-COT" not in i.text for i in items)  # cot_content is never used
    # the model-facing text never states the ground-truth letter as the answer
    assert "ANSWER: D" not in it.text
    assert it.to_dict()["answer_format"] == "choice"


def test_adapter_sampling_is_seeded_and_ordered(fake_dataset):
    cfg = BenchmarkConfig(name="mmlu_pro", sample_size=6)
    a = [i.question_id for i in load_benchmark(cfg, seed=5)]
    assert a == [i.question_id for i in load_benchmark(cfg, seed=5)]
    assert a != [i.question_id for i in load_benchmark(cfg, seed=6)]
    assert a == sorted(a, key=lambda q: int(q.split("-")[1])) and len(set(a)) == 6


def test_unknown_split_is_rejected(fake_dataset):
    with pytest.raises(ValueError, match="split"):
        load_benchmark(BenchmarkConfig(name="mmlu_pro", split="train"), seed=0)


class ScriptedProvider(InferenceProvider):
    name = "scripted"

    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    async def generate(self, request):
        return InferenceResponse(
            text=self.replies[request.model], model=request.model, provider=self.name,
            input_tokens=1, output_tokens=1, latency_s=0.0, stop_reason="stop",
        )  # fmt: skip

    async def health(self, models=None):
        return {"available": True}


async def test_choice_items_flow_through_a_round(fake_dataset):
    cfg = make_config(
        population=PopulationConfig(
            models=[ModelSpec(id="right", count=1), ModelSpec(id="wrong", count=1), ModelSpec(id="prose", count=1)]
        ),
        benchmark=BenchmarkConfig(name="mmlu_pro", sample_size=1),
    )  # fmt: skip
    item = load_benchmark(cfg.benchmark, cfg.seed)[0]
    provider = ScriptedProvider(
        {
            "right": f"Reasoning.\nANSWER: {item.ground_truth.lower()}",
            "wrong": "Reasoning.\nANSWER: (J)",
            "prose": "Reasoning.\nANSWER: opt00",
        }
    )
    agents = build_population(cfg)
    turns = await run_round(
        run_id="t", round_idx=0, question=item, agents=agents,
        adjacency=build_adjacency(cfg.topology, 3), config=cfg, provider=provider,
        semaphore=asyncio.Semaphore(3),
    )  # fmt: skip
    commit_round(agents, turns)
    by_model = {t.model: t for t in turns}
    assert by_model["right"].correct is True and by_model["right"].answer == item.ground_truth
    assert by_model["wrong"].answer == "J" and by_model["wrong"].correct is (
        item.ground_truth == "J"
    )
    assert by_model["prose"].parse_status == "parse_failure" and by_model["prose"].correct is None
