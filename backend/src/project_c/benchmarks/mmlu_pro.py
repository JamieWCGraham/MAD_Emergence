"""MMLU-Pro (TIGER-Lab/MMLU-Pro): 12,032 multiple-choice questions, up to 10 options each.

Methodological notes
--------------------
* The dataset is pinned to an exact Hugging Face commit (``REVISION``) and downloaded as
  parquet on first use into the git-ignored dataset cache. It is **not** stored in runs, so
  the revision is recorded in every run's benchmark metadata instead.
* Splits: ``test`` (12,032 questions) and ``validation`` (70 questions, 5 per category; useful
  for smoke tests). The validation split pads some questions with trailing ``N/A`` options;
  these are dropped from the prompt (option letters are never re-assigned).
* Sub-sampling is a seeded uniform sample over the split, returned in dataset order. The
  question's category and source are kept in ``difficulty`` metadata for stratified analysis.
* The prompt contains the question, lettered options and an instruction to end with
  ``ANSWER: <letter>``. The ground-truth letter is kept only in ``BenchmarkItem.ground_truth``.
* The dataset's ``cot_content`` field (a worked example for some questions) is never used.
"""

from __future__ import annotations

import pyarrow.parquet as pq

from project_c.benchmarks.base import BenchmarkAdapter, BenchmarkItem
from project_c.benchmarks.hf import cached_dataset_file
from project_c.evaluation.answers import CHOICE_LETTERS
from project_c.utils.seeding import derive_rng

DATASET = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
SPLIT_FILES = {
    "test": ("data/test-00000-of-00001.parquet", 12032),
    "validation": ("data/validation-00000-of-00001.parquet", 70),
}


def format_question(question: str, options: list[str]) -> str:
    """Render the model-facing prompt text for one item (no ground truth involved)."""
    lines = [f"{CHOICE_LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    last = CHOICE_LETTERS[len(options) - 1]
    return (
        f"{question.strip()}\n\nOptions:\n" + "\n".join(lines) + "\n\n"
        f"Choose the single best option. After your reasoning, end your response with a final "
        f"line of the form `ANSWER: <letter>`, where <letter> is one of A-{last}."
    )


def _trim_padding(options: list[str]) -> list[str]:
    opts = list(options)
    while opts and opts[-1].strip() == "N/A":
        opts.pop()
    return opts


class MMLUProBenchmark(BenchmarkAdapter):
    name = "mmlu_pro"
    description = (
        "MMLU-Pro: 12,032 multi-subject multiple-choice questions with up to 10 options "
        f"(A-J). Downloaded from Hugging Face ({DATASET}) on first use; answers are option letters."
    )

    def revision(self) -> str:
        return f"{DATASET}@{REVISION[:12]}"

    def info(self) -> dict[str, object]:
        return {**super().info(), "size": SPLIT_FILES["test"][1], "splits": list(SPLIT_FILES)}

    def _local_path(self, split: str):
        rel, _ = SPLIT_FILES[split]
        return cached_dataset_file(DATASET, REVISION, rel, "mmlu_pro")

    def load(self, split: str, sample_size: int | None, seed: int) -> list[BenchmarkItem]:
        if split not in SPLIT_FILES:
            raise ValueError(f"mmlu_pro split must be one of {sorted(SPLIT_FILES)}, got {split!r}")
        rows = pq.read_table(self._local_path(split)).to_pylist()
        expected = SPLIT_FILES[split][1]
        if len(rows) != expected:
            raise RuntimeError(
                f"mmlu_pro/{split} has {len(rows)} rows, expected {expected}; "
                "delete the cached file and retry."
            )
        if sample_size is not None and sample_size < len(rows):
            rng = derive_rng(seed, "benchmark_sample", self.name, split)
            rows = [rows[i] for i in sorted(rng.sample(range(len(rows)), sample_size))]
        rev = self.revision()
        items = []
        for row in rows:
            options = _trim_padding(row["options"])
            letter = row["answer"]
            if letter not in CHOICE_LETTERS[: len(options)]:
                raise RuntimeError(f"mmlu_pro question {row['question_id']}: bad answer {letter!r}")
            items.append(
                BenchmarkItem(
                    question_id=f"mmlu_pro-{row['question_id']}",
                    text=format_question(row["question"], options),
                    ground_truth=letter,
                    dataset=self.name,
                    dataset_revision=rev,
                    split=split,
                    difficulty={
                        "category": row["category"],
                        "src": row["src"],
                        "n_options": len(options),
                    },
                    answer_format="choice",
                )
            )
        return items
