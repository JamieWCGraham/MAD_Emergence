"""GSM8K adapter, deterministic dataset sampling and question pinning (offline)."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from conftest import make_config
from project_c.agents import build_population
from project_c.benchmarks import gsm8k as g
from project_c.benchmarks import load_benchmark
from project_c.benchmarks import mmlu_pro as mp
from project_c.dynamics.synchronous import plan_round
from project_c.evaluation import extract_answer
from project_c.paths import data_cache_dir
from project_c.schemas.config import BenchmarkConfig, ModelSpec, PopulationConfig
from project_c.topology import build_adjacency
from project_c.utils.seeding import derive_rng


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ("Janet sells 16-3-4=<<16-3-4=9>>9 duck eggs.\n9*2=<<9*2=18>>18\n#### 18", "18"),
        ("steps\n#### 1,250", "1250"),
        ("steps\n#### -7", "-7"),
        ("steps\n#### 3.50", "3.5"),
        ("a #### decoy\nreal\n#### 42", "42"),  # the last #### line wins
    ],
)
def test_parse_reference_answer(solution, expected):
    assert g.parse_reference_answer(solution) == expected


def test_parse_reference_answer_rejects_malformed_solutions():
    with pytest.raises(ValueError, match="####"):
        g.parse_reference_answer("no final answer here")
    with pytest.raises(ValueError):
        g.parse_reference_answer("x\n#### ")


@pytest.fixture
def fake_gsm8k(tmp_path, monkeypatch):
    rows = [
        {
            "question": f"Question {i}: what is {i} + {i}?",
            "answer": f"{i}+{i}=<<{i}+{i}={2 * i}>>{2 * i}\nSECRET-SOLUTION-{i}\n#### {2 * i}",
        }
        for i in range(30)
    ]
    path = tmp_path / "gsm.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setitem(g.SPLIT_FILES, "test", ("x", len(rows)))
    monkeypatch.setattr(g.GSM8KBenchmark, "_local_path", lambda self, split: path)
    return rows


def test_adapter_items_carry_ground_truth_only_in_the_evaluation_field(fake_gsm8k):
    items = load_benchmark(BenchmarkConfig(name="gsm8k"), seed=1)
    assert len(items) == 30 and all(i.answer_format == "numeric" for i in items)
    it = items[7]
    assert (it.question_id, it.ground_truth, it.split) == ("gsm8k-test-7", "14", "test")
    assert it.dataset == "gsm8k" and it.dataset_revision == f"{g.DATASET}@{g.REVISION[:12]}"
    assert it.text == "Question 7: what is 7 + 7?"
    assert "SECRET-SOLUTION" not in it.text and "<<" not in it.text  # reference solution unused
    assert it.difficulty == {"n_solution_steps": 2}


def test_ground_truth_never_reaches_the_prompt(fake_gsm8k):
    cfg = make_config(
        population=PopulationConfig(models=[ModelSpec(id="mock-a", count=2)]),
        benchmark=BenchmarkConfig(name="gsm8k", sample_size=3),
    )
    for item in load_benchmark(cfg.benchmark, cfg.seed):
        plans = plan_round(
            round_idx=0, question=item, agents=build_population(cfg),
            adjacency=build_adjacency(cfg.topology, 2), config=cfg,
        )  # fmt: skip
        for p in plans:
            assert "SECRET" not in str(p.request.messages)
            assert f"ANSWER: {item.ground_truth}" not in str(p.request.messages)


def test_unknown_split_and_row_count_checks(fake_gsm8k, monkeypatch):
    with pytest.raises(ValueError, match="split"):
        load_benchmark(BenchmarkConfig(name="gsm8k", split="validation"), seed=0)
    monkeypatch.setitem(g.SPLIT_FILES, "test", ("x", 31))
    with pytest.raises(RuntimeError, match="expected 31"):
        load_benchmark(BenchmarkConfig(name="gsm8k"), seed=0)


def test_answers_are_scored_with_the_numeric_canonicaliser(fake_gsm8k):
    item = load_benchmark(BenchmarkConfig(name="gsm8k"), seed=0)[10]  # truth "20"
    from project_c.evaluation import answers_match

    for raw in ("20", "$20.00", "20.0", "20 apples", "20."):
        ext = extract_answer(f"work\nANSWER: {raw}")
        assert answers_match(ext.answer, item.ground_truth) is True, raw
    assert answers_match(extract_answer("ANSWER: 21").answer, item.ground_truth) is False


# ---- deterministic sampling -------------------------------------------------------------------
def test_sampling_is_deterministic_seeded_and_independent_of_everything_else(fake_gsm8k):
    cfg = BenchmarkConfig(name="gsm8k", sample_size=8)
    a = [i.question_id for i in load_benchmark(cfg, seed=11)]
    assert a == [i.question_id for i in load_benchmark(cfg, seed=11)]
    assert a != [i.question_id for i in load_benchmark(cfg, seed=12)]
    assert a == sorted(a, key=lambda q: int(q.rsplit("-", 1)[1])) and len(set(a)) == 8
    # a larger sample from the same seed is not required to be a superset, but the same
    # (seed, sample_size) must be identical whatever the experimental condition or population
    cond = make_config(seed=11, benchmark=cfg)
    other = make_config(
        seed=11, benchmark=cfg, population=PopulationConfig(models=[ModelSpec(id="x", count=5)])
    )
    assert [i.question_id for i in load_benchmark(cond.benchmark, cond.seed)] == a
    assert [i.question_id for i in load_benchmark(other.benchmark, other.seed)] == a


def test_sampling_golden_values_pin_the_sampler_across_python_versions():
    """Sampling = sorted(random.Random(sha256-derived seed).sample(range(n), k)). If a Python
    release ever changed ``random.sample`` this would fail loudly; use ``benchmark.question_ids``
    (or ``project-c freeze``) to pin questions across environments regardless."""
    assert sorted(derive_rng(42, "benchmark_sample", "gsm8k", "test").sample(range(1319), 5)) == [
        58, 363, 434, 640, 1148,
    ]  # fmt: skip
    assert sorted(derive_rng(42, "benchmark_sample", mp.MMLUProBenchmark.name, "test").sample(range(12032), 4)) == [
        4469, 5248, 6884, 9412,
    ]  # fmt: skip
    assert (
        len(
            {
                tuple(
                    sorted(
                        derive_rng(s, "benchmark_sample", "gsm8k", "test").sample(range(1319), 5)
                    )
                )
                for s in range(20)
            }
        )
        == 20
    )


# ---- pinned question ids ----------------------------------------------------------------------
def test_question_ids_pin_exact_questions_in_the_given_order(fake_gsm8k):
    cfg = BenchmarkConfig(name="gsm8k", question_ids=["gsm8k-test-9", "gsm8k-test-2"])
    items = load_benchmark(cfg, seed=999)  # the seed is irrelevant when questions are pinned
    assert [i.question_id for i in items] == ["gsm8k-test-9", "gsm8k-test-2"]
    assert items[0].ground_truth == "18"


def test_question_ids_validation(fake_gsm8k):
    with pytest.raises(ValueError, match="not found"):
        load_benchmark(BenchmarkConfig(name="gsm8k", question_ids=["gsm8k-test-999"]), seed=0)
    with pytest.raises(ValidationError, match="mutually exclusive"):
        BenchmarkConfig(name="gsm8k", sample_size=3, question_ids=["gsm8k-test-1"])
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkConfig(name="gsm8k", question_ids=["a", "a"])


# ---- the real dataset (runs only when it has been downloaded) -----------------------------------
real = data_cache_dir() / "gsm8k" / g.REVISION / g.SPLIT_FILES["test"][0]


@pytest.mark.skipif(not real.exists(), reason="GSM8K not downloaded (first real run caches it)")
def test_real_gsm8k_test_split_if_cached():
    items = load_benchmark(BenchmarkConfig(name="gsm8k"), seed=0)
    assert len(items) == 1319
    assert items[0].ground_truth == "18" and items[0].text.startswith("Janet")
    assert all(i.ground_truth.lstrip("-").replace(".", "", 1).isdigit() for i in items)
