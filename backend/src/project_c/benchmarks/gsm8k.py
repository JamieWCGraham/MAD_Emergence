"""GSM8K (openai/gsm8k, ``main`` config): grade-school maths word problems, integer-ish answers.

Methodological notes
--------------------
* Pinned to an exact Hugging Face commit (``REVISION``) and downloaded as parquet on first use
  into the git-ignored dataset cache; the revision is recorded in every run's benchmark metadata.
* Splits: ``test`` (1,319 questions, the standard evaluation split) and ``train`` (7,473).
* The dataset has no question ids; ``gsm8k-<split>-<row>`` uses the row index in the pinned
  parquet file, which is stable for a given revision.
* Sub-sampling is a seeded uniform sample over the split, returned in dataset order (the same
  procedure as the other adapters), so runs with equal ``seed`` and ``sample_size`` use
  identical questions regardless of the experimental condition.
* The reference solution (with its ``<<calc>>`` annotations) is **never** used; only the number
  after ``####`` becomes the ground truth. The model-facing text is the question alone.
* Answers are numeric: the model's ``ANSWER:`` value and the ground truth go through the same
  canonicaliser (commas, currency, trailing zeros, fractions).
"""

from __future__ import annotations

import re

import pyarrow.parquet as pq

from project_c.benchmarks.base import BenchmarkAdapter, BenchmarkItem
from project_c.benchmarks.hf import cached_dataset_file
from project_c.evaluation.answers import normalize_answer
from project_c.utils.seeding import derive_rng

DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
SPLIT_FILES = {
    "test": ("main/test-00000-of-00001.parquet", 1319),
    "train": ("main/train-00000-of-00001.parquet", 7473),
}
_FINAL_RE = re.compile(r"####\s*(?P<ans>.+?)\s*$", re.MULTILINE)


def parse_reference_answer(solution: str) -> str:
    """The final numeric answer after ``####`` in a GSM8K reference solution."""
    matches = list(_FINAL_RE.finditer(solution))
    if not matches:
        raise ValueError("GSM8K solution has no '####' final answer line")
    canonical = normalize_answer(matches[-1].group("ans"))
    if canonical is None:
        raise ValueError(f"GSM8K final answer is empty: {matches[-1].group(0)!r}")
    return canonical


class GSM8KBenchmark(BenchmarkAdapter):
    name = "gsm8k"
    description = (
        "GSM8K: 1,319 test / 7,473 train grade-school maths word problems with numeric answers. "
        f"Downloaded from Hugging Face ({DATASET}) on first use."
    )

    def revision(self) -> str:
        return f"{DATASET}@{REVISION[:12]}"

    def info(self) -> dict[str, object]:
        return {**super().info(), "size": SPLIT_FILES["test"][1], "splits": list(SPLIT_FILES)}

    def _local_path(self, split: str):
        rel, _ = SPLIT_FILES[split]
        return cached_dataset_file(DATASET, REVISION, rel, "gsm8k")

    def load(self, split: str, sample_size: int | None, seed: int) -> list[BenchmarkItem]:
        if split not in SPLIT_FILES:
            raise ValueError(f"gsm8k split must be one of {sorted(SPLIT_FILES)}, got {split!r}")
        rows = pq.read_table(self._local_path(split)).to_pylist()
        expected = SPLIT_FILES[split][1]
        if len(rows) != expected:
            raise RuntimeError(
                f"gsm8k/{split} has {len(rows)} rows, expected {expected}; "
                "delete the cached file and retry."
            )
        indexed = list(enumerate(rows))
        if sample_size is not None and sample_size < len(indexed):
            rng = derive_rng(seed, "benchmark_sample", self.name, split)
            indexed = [indexed[i] for i in sorted(rng.sample(range(len(indexed)), sample_size))]
        rev = self.revision()
        return [
            BenchmarkItem(
                question_id=f"gsm8k-{split}-{i}",
                text=row["question"].strip(),
                ground_truth=parse_reference_answer(row["answer"]),
                dataset=self.name,
                dataset_revision=rev,
                split=split,
                difficulty={"n_solution_steps": len(row["answer"].strip().splitlines()) - 1},
            )
            for i, row in indexed
        ]
