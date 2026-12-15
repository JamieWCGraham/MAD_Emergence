"""Benchmark adapter interface and built-in adapters (custom questions, synthetic set)."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from project_c.evaluation.answers import AnswerFormat
from project_c.schemas.config import BenchmarkConfig
from project_c.utils.seeding import derive_rng

DATA_DIR = Path(__file__).parent / "data"


@dataclass(frozen=True)
class BenchmarkItem:
    """One benchmark question.

    ``ground_truth`` is for evaluation only. Prompt builders receive just ``text`` so the
    answer cannot leak into inference requests.
    """

    question_id: str
    text: str
    ground_truth: str | None
    dataset: str
    dataset_revision: str
    split: str
    difficulty: dict[str, Any] = field(default_factory=dict)
    # How answers are extracted/compared: "numeric" (default) or "choice" (option letter).
    answer_format: AnswerFormat = "numeric"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["id"] = d.pop("question_id")
        return d


class BenchmarkAdapter(ABC):
    """Interface for benchmark datasets (future: GSM8K, MATH, MMLU, GPQA, debate sets)."""

    name: str
    description: str = ""

    @abstractmethod
    def revision(self) -> str: ...

    @abstractmethod
    def load(self, split: str, sample_size: int | None, seed: int) -> list[BenchmarkItem]: ...

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "revision": self.revision()}


class SyntheticBenchmark(BenchmarkAdapter):
    name = "synthetic"
    description = (
        "Small bundled arithmetic/word-problem set with numeric answers. Questions containing "
        "a backticked expression can be 'solved' by the mock provider."
    )

    data_file = "synthetic_v1.json"

    def _raw(self) -> dict[str, Any]:
        return json.loads((DATA_DIR / self.data_file).read_text())

    def revision(self) -> str:
        return str(self._raw()["revision"])

    def info(self) -> dict[str, Any]:
        return {**super().info(), "size": len(self._raw()["items"]), "splits": ["test"]}

    def load(self, split: str, sample_size: int | None, seed: int) -> list[BenchmarkItem]:
        raw = self._raw()
        items = [
            BenchmarkItem(
                question_id=it["id"],
                text=it["question"],
                ground_truth=str(it["answer"]),
                dataset=self.name,
                dataset_revision=raw["revision"],
                split="test",
                difficulty={"level": it.get("difficulty")},
            )
            for it in raw["items"]
        ]
        if sample_size is not None and sample_size < len(items):
            rng = derive_rng(seed, "benchmark_sample", self.name)
            idx = sorted(rng.sample(range(len(items)), sample_size))
            items = [items[i] for i in idx]
        return items


class SyntheticHardBenchmark(SyntheticBenchmark):
    name = "synthetic_hard"
    data_file = "synthetic_hard_v1.json"
    description = (
        "Harder numeric reasoning set (number theory, counting, combinatorics, multi-step "
        "arithmetic). Ground truths are computed by exact brute force in scripts/generate_hard_set.py. "
        "Not solvable by the mock provider."
    )


class CustomBenchmark(BenchmarkAdapter):
    name = "custom"
    description = "Manually entered questions (ground truth optional)."

    def __init__(self, cfg: BenchmarkConfig) -> None:
        self.cfg = cfg

    def revision(self) -> str:
        payload = json.dumps([q.model_dump() for q in self.cfg.questions or []], sort_keys=True)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:16]

    def load(self, split: str, sample_size: int | None, seed: int) -> list[BenchmarkItem]:
        rev = self.revision()
        items = [
            BenchmarkItem(
                question_id=q.id or f"q{i + 1}",
                text=q.question.strip(),
                ground_truth=q.answer.strip() if q.answer and q.answer.strip() else None,
                dataset=self.name,
                dataset_revision=rev,
                split=split,
            )
            for i, q in enumerate(self.cfg.questions or [])
        ]
        ids = [i.question_id for i in items]
        if len(set(ids)) != len(ids):
            raise ValueError("custom question ids must be unique")
        return items[:sample_size] if sample_size else items


def _adapter(cfg: BenchmarkConfig) -> BenchmarkAdapter:
    if cfg.name == "custom":
        return CustomBenchmark(cfg)
    if cfg.name == "synthetic_hard":
        return SyntheticHardBenchmark()
    if cfg.name == "mmlu_pro":
        from project_c.benchmarks.mmlu_pro import MMLUProBenchmark

        return MMLUProBenchmark()
    if cfg.name == "gsm8k":
        from project_c.benchmarks.gsm8k import GSM8KBenchmark

        return GSM8KBenchmark()
    return SyntheticBenchmark()


def load_benchmark(cfg: BenchmarkConfig, seed: int) -> list[BenchmarkItem]:
    """The experiment's questions: a seeded sample of the split, or the pinned ``question_ids``.

    Both are deterministic, and independent of the experimental condition, so conditions
    compared at equal ``seed``/``sample_size`` (or the same ``question_ids``) see identical items.
    """
    adapter = _adapter(cfg)
    if cfg.question_ids is None:
        return adapter.load(cfg.split, cfg.sample_size, seed)
    by_id = {i.question_id: i for i in adapter.load(cfg.split, None, seed)}
    missing = [q for q in cfg.question_ids if q not in by_id]
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise ValueError(f"question_ids not found in {cfg.name}/{cfg.split}: {shown}")
    return [by_id[q] for q in cfg.question_ids]


def _lazy_info(module: str, cls: str) -> dict[str, Any]:
    import importlib

    return getattr(importlib.import_module(module), cls)().info()


def available_benchmarks() -> list[dict[str, Any]]:
    return [
        SyntheticBenchmark().info(),
        SyntheticHardBenchmark().info(),
        _lazy_info("project_c.benchmarks.gsm8k", "GSM8KBenchmark"),
        _lazy_info("project_c.benchmarks.mmlu_pro", "MMLUProBenchmark"),
        {
            "name": "custom",
            "description": CustomBenchmark.description,
            "revision": "per-run content hash",
        },
    ]
