import math
import random

import pytest

from conftest import make_config
from project_c.metrics import (
    answer_entropy,
    compute_run_metrics,
    consensus,
    correction_corruption,
    family_entropy,
    individual_accuracy,
    is_erroneous_consensus,
    majority_vote,
)
from project_c.schemas.config import AggregationConfig
from project_c.schemas.records import AgentTurn, RoundRecord


def test_individual_accuracy_excludes_invalid_and_reports_them():
    r = individual_accuracy([True, False, None, True])
    assert r["n_valid"] == 3 and r["n_invalid"] == 1 and r["accuracy"] == pytest.approx(2 / 3)
    assert individual_accuracy([None])["accuracy"] is None


def test_majority_vote_and_tie_break_policies():
    assert majority_vote(["a", "b", "b", None]) == ("b", False)
    assert majority_vote([None, None]) == (None, False)
    tied = ["b", "a", "b", "a"]
    assert majority_vote(tied, "lexicographic") == ("a", True)
    assert majority_vote(tied, "first") == ("b", True)
    first = majority_vote(tied, "seeded_random", random.Random(1))
    assert first == majority_vote(tied, "seeded_random", random.Random(1))  # reproducible
    assert first[0] in {"a", "b"} and first[1] is True


def test_entropy_and_consensus_analytic_values():
    assert answer_entropy(["x", "x", "x", "x"]) == 0.0
    assert answer_entropy(["x", "x", "y", "y"]) == pytest.approx(1.0)
    assert answer_entropy(["a", "b", "c", "d"]) == pytest.approx(2.0)
    assert answer_entropy([None]) is None
    assert consensus(["x", "x", "y", "z"]) == 0.5
    assert consensus(["x", "x", None, None]) == 1.0  # over valid answers


def test_erroneous_consensus_with_thresholds():
    assert is_erroneous_consensus(["7", "7", "7", "7"], truth="8") is True
    assert is_erroneous_consensus(["8", "8", "8", "8"], truth="8") is False
    assert is_erroneous_consensus(["7", "7", "7", "8"], truth="8") is False
    assert is_erroneous_consensus(["7", "7", "7", "8"], truth="8", threshold=0.75) is True
    assert is_erroneous_consensus(["7", "7", None, "7"], truth="8") is False  # invalid breaks it
    assert is_erroneous_consensus(["7"], truth=None) is None


def test_correction_and_corruption_with_denominators():
    prev = [False, False, False, True, True, None]
    curr = [True, False, None, False, True, True]
    r = correction_corruption(prev, curr)
    assert (r["n_correction"], r["n_stay_incorrect"]) == (1, 1)
    assert (r["n_corruption"], r["n_stay_correct"]) == (1, 1)
    assert r["n_invalid_transitions"] == 2
    assert r["p_correction"] == 0.5 and r["p_corruption"] == 0.5
    assert correction_corruption([True], [True])["p_correction"] is None  # empty denominator


def test_family_entropy():
    assert family_entropy(["q", "q", "g", "g"]) == pytest.approx(1.0)
    assert family_entropy(["q", "q", "q", "q"]) == 0.0
    assert family_entropy(["a", "b", "c", "d"]) == pytest.approx(math.log2(4))


def _turn(agent_id, rnd, answer, truth, prev_answer=None):
    correct = None if answer is None else answer == truth
    prev_correct = None if prev_answer is None else prev_answer == truth
    return AgentTurn(
        agent_id=agent_id, model="m", family="f" if agent_id < "a2" else "g", round=rnd,
        messages=[], request_params={}, answer=answer, correct=correct,
        previous_answer=prev_answer, previous_correct=prev_correct,
        parse_status="ok" if answer is not None else "parse_failure",
        input_tokens=10, output_tokens=5,
    )  # fmt: skip


def test_run_metrics_on_synthetic_trajectory_with_known_values():
    """4 agents, 2 questions (truth '1' and '2'); hand-computed expectations."""
    cfg = make_config(aggregation=AggregationConfig(tie_break="lexicographic"))
    questions = [
        {"id": "q1", "ground_truth": "1"},
        {"id": "q2", "ground_truth": "2"},
    ]
    r0 = {"q1": ["1", "1", "0", "0"], "q2": ["2", "9", "9", "9"]}
    r1 = {"q1": ["1", "1", "1", "1"], "q2": ["9", "9", "9", "9"]}
    truths = {"q1": "1", "q2": "2"}
    records = []
    for rnd, data in ((0, r0), (1, r1)):
        for qid, answers in data.items():
            prevs = r0[qid] if rnd == 1 else [None] * 4
            records.append(
                RoundRecord(
                    run_id="r", question_id=qid, round=rnd,
                    agents=[_turn(f"a{i}", rnd, a, truths[qid], prevs[i]) for i, a in enumerate(answers)],
                )
            )  # fmt: skip
    m = compute_run_metrics(cfg, questions, records)
    r0m, r1m = m["rounds"]
    assert r0m["individual"]["accuracy"] == pytest.approx(3 / 8)  # 2 correct on q1, 1 on q2
    assert r1m["individual"]["accuracy"] == pytest.approx(4 / 8)
    # round 0: q1 is a 2-2 tie broken lexicographically to the wrong '0'; q2 majority '9' is wrong
    assert r0m["collective"]["accuracy"] == 0.0
    assert r0m["collective"]["n_ties_broken"] == 1
    assert r1m["collective"]["accuracy"] == pytest.approx(0.5)  # q1 right, q2 wrong
    assert r1m["erroneous_consensus"]["frequency"] == pytest.approx(0.5)  # q2 unanimous & wrong
    assert r1m["mean_consensus"] == pytest.approx(1.0)
    assert r1m["mean_answer_entropy"] == pytest.approx(0.0)
    # transitions: q1 2 wrong->right (corrections), q1 2 right->right; q2: 1 right->wrong
    t = r1m["transitions"]
    assert (t["n_correction"], t["n_corruption"]) == (2, 1)
    assert t["p_correction"] == pytest.approx(2 / 5)  # 5 previously incorrect: 2 (q1) + 3 (q2)
    assert t["p_corruption"] == pytest.approx(1 / 3)  # 3 previously correct: 2 (q1) + 1 (q2)
    assert m["total_tokens"] == 16 * 15
