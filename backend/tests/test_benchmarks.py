"""Bundled benchmark sets."""

from __future__ import annotations

import pytest

from project_c.benchmarks.base import load_benchmark
from project_c.schemas.config import BenchmarkConfig


@pytest.mark.parametrize("name", ["synthetic", "synthetic_hard"])
def test_bundled_sets_are_well_formed(name):
    items = load_benchmark(BenchmarkConfig(name=name), seed=0)
    assert len(items) >= 12
    assert len({i.question_id for i in items}) == len(items)
    assert all(i.ground_truth for i in items)
    float(items[0].ground_truth)  # numeric answers


def test_hard_set_is_sampled_deterministically():
    cfg = BenchmarkConfig(name="synthetic_hard", sample_size=5)
    a = [i.question_id for i in load_benchmark(cfg, seed=7)]
    b = [i.question_id for i in load_benchmark(cfg, seed=7)]
    assert a == b and len(a) == 5
