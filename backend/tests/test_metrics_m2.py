"""Milestone 2 metrics: error correlation, near-consensus, multiple choice truth, uncertainty.

All expected values are derived by hand in the test docstrings/comments.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import make_config
from project_c.metrics import (
    compute_run_metrics,
    correctness_correlation,
    pairwise_error_correlation,
)
from project_c.metrics.uncertainty import (
    cluster_ratio_ci,
    mcnemar_exact,
    paired_ratio_difference_ci,
)
from project_c.schemas.config import AggregationConfig, AnalysisConfig
from project_c.schemas.records import AgentTurn, RoundRecord


# ---- pairwise error correlation -------------------------------------------------------------
def test_correlation_perfect_anti_and_undefined_cases():
    assert correctness_correlation([1, 1, 0, 0], [1, 1, 0, 0])[0] == pytest.approx(1.0)
    assert correctness_correlation([1, 1, 0, 0], [0, 0, 1, 1])[0] == pytest.approx(-1.0)
    # zero variance (an agent that is always right) -> undefined, not 0 and not 1
    assert correctness_correlation([1, 1, 1, 1], [1, 0, 1, 0]) == (None, 4)
    assert correctness_correlation([0, 0], [1, 0]) == (None, 2)
    # too few shared questions
    assert correctness_correlation([True, None], [None, True]) == (None, 0)
    assert correctness_correlation([True], [False])[0] is None


def test_correlation_value_matches_phi_coefficient_by_hand():
    """x = 1,1,1,0,0,0,0,0 ; y = 1,1,0,1,0,0,0,0 -> 2x2 table a=2 (11), b=1 (10), c=1 (01), d=4.
    phi = (ad - bc) / sqrt((a+b)(c+d)(a+c)(b+d)) = (8 - 1) / sqrt(3 * 5 * 3 * 5) = 7/15."""
    x = [1, 1, 1, 0, 0, 0, 0, 0]
    y = [1, 1, 0, 1, 0, 0, 0, 0]
    r, n = correctness_correlation([bool(v) for v in x], [bool(v) for v in y])
    assert n == 8 and r == pytest.approx(7 / 15)
    # equals numpy's Pearson on the same data
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_invalid_responses_are_dropped_pairwise_not_treated_as_wrong():
    a = [True, False, None, True, False]
    b = [True, False, True, None, False]
    r, n = correctness_correlation(a, b)
    assert n == 3 and r == pytest.approx(1.0)  # only questions 0, 1, 4 count


def test_pairwise_matrix_means_and_family_split():
    # q:   0 1 2 3
    a0 = [1, 1, 0, 0]  # family f
    a1 = [1, 1, 0, 0]  # family f  corr(a0,a1)=+1 (within)
    a2 = [0, 0, 1, 1]  # family g  corr(a0,a2)=-1, corr(a1,a2)=-1 (cross)
    a3 = [1, 1, 1, 1]  # family g  always right: undefined with everyone
    res = pairwise_error_correlation(
        [[bool(v) for v in row] for row in (a0, a1, a2, a3)], ["f", "f", "g", "g"]
    )
    m = res["matrix"]
    assert m[0][1] == m[1][0] == pytest.approx(1.0)
    assert m[0][2] == pytest.approx(-1.0) and m[1][2] == pytest.approx(-1.0)
    assert m[0][0] == pytest.approx(1.0) and m[3][3] is None  # diagonal undefined at zero variance
    assert all(m[3][j] is None for j in range(3))
    assert res["n_pairs_defined"] == 3 and res["n_pairs_undefined"] == 3
    assert res["mean"] == pytest.approx((1 - 1 - 1) / 3)
    assert res["mean_within_family"] == pytest.approx(1.0)  # pairs (0,1) defined; (2,3) not
    assert res["mean_cross_family"] == pytest.approx(-1.0)
    assert (res["n_pairs_within_family"], res["n_pairs_cross_family"]) == (1, 2)
    assert res["n_shared_questions"][0][2] == 4


# ---- run-level metrics on a hand-built trajectory ------------------------------------------------
def turn(agent, rnd, answer, truth, family="f", prev=None, fmt="numeric"):
    from project_c.evaluation import answers_match

    correct = answers_match(answer, truth, fmt)
    prev_correct = answers_match(prev, truth, fmt)
    return AgentTurn(
        agent_id=agent, model="m", family=family, round=rnd, messages=[], request_params={},
        answer=answer, correct=correct, previous_answer=prev, previous_correct=prev_correct,
        parse_status="ok" if answer is not None else "parse_failure",
        input_tokens=10, output_tokens=5,
    )  # fmt: skip


def record(qid, rnd, answers, truth, prevs=None, fmt="numeric", fams=("f", "f", "g", "g")):
    prevs = prevs or [None] * len(answers)
    return RoundRecord(
        run_id="r", question_id=qid, round=rnd,
        agents=[
            turn(f"a{i}", rnd, a, truth, fams[i], prevs[i], fmt) for i, a in enumerate(answers)
        ],
    )  # fmt: skip


def test_multiple_choice_truth_is_compared_in_letter_space():
    """Regression: truth 'B' was canonicalised by the numeric normaliser to 'b', so the plurality
    vote and erroneous-consensus metrics were wrong for every MMLU-Pro run."""
    cfg = make_config()
    questions = [
        {"id": "q1", "ground_truth": "B", "answer_format": "choice"},
        {"id": "q2", "ground_truth": "C", "answer_format": "choice"},
    ]
    recs = [
        record("q1", 0, ["B", "B", "B", "A"], "B", fmt="choice"),  # plurality B: correct
        record("q2", 0, ["A", "A", "A", "A"], "C", fmt="choice"),  # unanimous wrong
    ]
    r0 = compute_run_metrics(cfg, questions, recs)["rounds"][0]
    assert r0["collective"]["accuracy"] == pytest.approx(0.5) and r0["collective"]["n_correct"] == 1
    assert r0["erroneous_consensus"]["n"] == 1
    assert r0["individual"]["accuracy"] == pytest.approx(3 / 8)


def test_near_consensus_thresholds_and_unanimity():
    cfg = make_config(aggregation=AggregationConfig(near_consensus_thresholds=[0.75, 0.6]))
    questions = [{"id": f"q{i}", "ground_truth": "1"} for i in range(4)]
    recs = [
        record("q0", 0, ["9", "9", "9", "9"], "1"),  # unanimous wrong: counts at 1.0, 0.75, 0.6
        record("q1", 0, ["9", "9", "9", "1"], "1"),  # 3/4 wrong: 0.75 and 0.6 but not unanimity
        record("q2", 0, ["9", "9", "1", "1"], "1"),  # 2/4 wrong: below both thresholds
        record("q3", 0, ["9", "9", "9", None], "1"),  # invalid breaks unanimity, 3/4 near
    ]
    r0 = compute_run_metrics(cfg, questions, recs)["rounds"][0]
    assert r0["erroneous_consensus"]["n"] == 1 and r0["erroneous_consensus"]["n_scored"] == 4
    assert r0["near_consensus"]["0.75"]["n"] == 3 and r0["near_consensus"]["0.6"]["n"] == 3
    assert r0["near_consensus"]["0.75"]["frequency"] == pytest.approx(0.75)


def test_error_correlation_is_computed_per_round_and_by_family():
    cfg = make_config()
    truths = ["1"] * 4
    questions = [{"id": f"q{i}", "ground_truth": "1"} for i in range(4)]
    # round 0: agents a0,a1 (family f) fail together on q2,q3; a2,a3 (family g) fail on q0,q1
    r0 = {
        "q0": ["1", "1", "0", "0"], "q1": ["1", "1", "0", "0"],
        "q2": ["0", "0", "1", "1"], "q3": ["0", "0", "1", "1"],
    }  # fmt: skip
    # round 1: everyone always right -> zero variance -> undefined
    r1 = {q: ["1"] * 4 for q in r0}
    recs = [record(q, 0, a, "1") for q, a in r0.items()]
    recs += [record(q, 1, a, "1", prevs=r0[q]) for q, a in r1.items()]
    rounds = compute_run_metrics(cfg, questions, recs)["rounds"]
    e0, e1 = rounds[0]["error_correlation"], rounds[1]["error_correlation"]
    assert e0["agents"] == ["a0", "a1", "a2", "a3"] and e0["n_questions"] == 4
    assert e0["matrix"][0][1] == pytest.approx(1.0) and e0["matrix"][2][3] == pytest.approx(1.0)
    assert e0["matrix"][0][2] == pytest.approx(-1.0)
    assert e0["mean_within_family"] == pytest.approx(1.0) and e0[
        "mean_cross_family"
    ] == pytest.approx(-1.0)
    assert e0["mean"] == pytest.approx((2 * 1.0 + 4 * -1.0) / 6)
    assert e1["mean"] is None and e1["n_pairs_defined"] == 0 and e1["n_pairs_undefined"] == 6
    assert truths  # silence unused


def test_questions_without_ground_truth_are_excluded_from_correlation_and_ci():
    cfg = make_config()
    questions = [{"id": "q0", "ground_truth": "1"}, {"id": "q1", "ground_truth": None}]
    recs = [record("q0", 0, ["1", "0", "1", "0"], "1"), record("q1", 0, ["5", "5", "5", "5"], None)]
    r0 = compute_run_metrics(cfg, questions, recs)["rounds"][0]
    assert r0["error_correlation"]["n_questions"] == 1
    assert r0["collective"]["n_scored"] == 1 and r0["ci"]["collective_accuracy"]["n_questions"] == 1
    assert r0["mean_consensus"] == pytest.approx((0.5 + 1.0) / 2)  # entropy/consensus still use q1


def test_run_metrics_contain_cumulative_compute_and_uncertainty_settings():
    cfg = make_config(analysis=AnalysisConfig(bootstrap_samples=100, min_questions_for_ci=2))
    questions = [{"id": f"q{i}", "ground_truth": "1"} for i in range(3)]
    recs = [record(f"q{i}", r, ["1", "0", "1", "1"], "1") for r in (0, 1) for i in range(3)]
    m = compute_run_metrics(cfg, questions, recs)
    assert [r["cumulative"] for r in m["rounds"]] == [
        {"calls": 12, "tokens": 180},
        {"calls": 24, "tokens": 360},
    ]
    assert m["analysis"]["bootstrap_samples"] == 100
    ci = m["rounds"][0]["ci"]["individual_accuracy"]
    assert ci["estimate"] == pytest.approx(0.75) and ci["n_boot"] == 100 and ci["lo"] is not None
    assert m["headline"]["metric"] == "collective_accuracy" and m["headline"]["value"] == 1.0


def test_transition_ci_uses_per_question_counts():
    """q0: both wrong agents are corrected (2/2 corrections); q1: nothing changes. The pooled
    P(correction) = 2/(2+2) = 0.5 with denominators from both questions."""
    cfg = make_config(analysis=AnalysisConfig(bootstrap_samples=100, min_questions_for_ci=2))
    questions = [{"id": "q0", "ground_truth": "1"}, {"id": "q1", "ground_truth": "1"}]
    r0 = {"q0": ["0", "0", "1", "1"], "q1": ["0", "0", "1", "1"]}
    r1 = {"q0": ["1", "1", "1", "1"], "q1": ["0", "0", "1", "1"]}
    recs = [record(q, 0, a, "1") for q, a in r0.items()]
    recs += [record(q, 1, a, "1", prevs=r0[q]) for q, a in r1.items()]
    m = compute_run_metrics(cfg, questions, recs)
    t = m["rounds"][1]["transitions"]
    assert t["p_correction"] == 0.5 and t["p_corruption"] == 0.0
    assert m["per_question"]["q0"][1]["n_correction"] == 2
    assert m["per_question"]["q0"][1]["n_prev_incorrect"] == 2
    assert m["rounds"][1]["ci"]["p_correction"]["estimate"] == 0.5
    assert m["rounds"][0]["ci"]["p_correction"]["reason"] == "no scored observations"


# ---- bootstrap --------------------------------------------------------------------------------
def test_bootstrap_is_deterministic_and_seed_dependent():
    rng = np.random.default_rng(0)
    num = rng.integers(0, 2, 60).astype(float)
    den = np.ones(60)
    a = cluster_ratio_ci(num, den, n_boot=500, seed=1)
    assert a == cluster_ratio_ci(num, den, n_boot=500, seed=1)
    assert a != cluster_ratio_ci(num, den, n_boot=500, seed=2)
    assert a["estimate"] == pytest.approx(num.mean())
    assert a["lo"] <= a["estimate"] <= a["hi"] and a["method"] == "question_bootstrap_percentile"


def test_bootstrap_degenerate_and_insufficient_data_report_no_interval():
    ci = cluster_ratio_ci([1.0] * 20, [1.0] * 20, n_boot=200)
    assert ci["lo"] == ci["hi"] == 1.0  # all correct: genuinely zero resampling variance
    few = cluster_ratio_ci([1.0, 0.0, 1.0], [1.0] * 3, min_questions=10)
    assert few["lo"] is None and few["hi"] is None and few["estimate"] == pytest.approx(2 / 3)
    assert "fewer than 10" in few["reason"]
    none = cluster_ratio_ci([0.0, 0.0], [0.0, 0.0])
    assert none["estimate"] is None and none["reason"] == "no scored observations"


def test_bootstrap_interval_width_matches_the_binomial_standard_error():
    """n=200 questions at p=0.5: SE = sqrt(.25/200) = 0.0354, so the 95% CI is about +-0.069."""
    num = np.array([1.0] * 100 + [0.0] * 100)
    ci = cluster_ratio_ci(num, np.ones(200), n_boot=4000, seed=3)
    assert ci["hi"] - ci["lo"] == pytest.approx(2 * 1.96 * math.sqrt(0.25 / 200), rel=0.12)
    assert ci["lo"] < 0.5 < ci["hi"]


def test_question_level_resampling_is_wider_than_treating_responses_as_independent():
    """5 agents per question, but each question is all-right or all-wrong (perfect within-question
    correlation). 40 questions at 50%: question-level SE = sqrt(.25/40) = 0.079; a naive response-
    level SE would be sqrt(.25/200) = 0.035, understating the uncertainty 2.2-fold."""
    num = np.array([5.0] * 20 + [0.0] * 20)
    ci = cluster_ratio_ci(num, np.full(40, 5.0), n_boot=4000, seed=4)
    naive_width = 2 * 1.96 * math.sqrt(0.25 / 200)
    assert (ci["hi"] - ci["lo"]) > 1.8 * naive_width


def test_confidence_level_is_respected():
    num = np.array([1.0] * 60 + [0.0] * 40)
    narrow = cluster_ratio_ci(num, np.ones(100), n_boot=3000, level=0.80, seed=5)
    wide = cluster_ratio_ci(num, np.ones(100), n_boot=3000, level=0.99, seed=5)
    assert narrow["hi"] - narrow["lo"] < wide["hi"] - wide["lo"] and narrow["level"] == 0.80


def test_large_question_sets_are_resampled_in_blocks_without_changing_the_result_type():
    n = 6000
    num = (np.arange(n) % 3 == 0).astype(float)
    ci = cluster_ratio_ci(num, np.ones(n), n_boot=300, seed=1)
    assert ci["n_questions"] == n and ci["lo"] < 1 / 3 < ci["hi"]


def test_paired_difference_ci():
    n = 100
    a = np.array([1.0] * 70 + [0.0] * 30)
    # b is a on the first 100 except 20 discordant questions that a gets right and b wrong
    b = a.copy()
    b[:20] = 0.0
    d = paired_ratio_difference_ci(a, np.ones(n), b, np.ones(n), n_boot=3000, seed=1)
    assert d["estimate"] == pytest.approx(0.20)
    assert d["lo"] > 0.0 and d["p_boot_nonpositive"] == 0.0  # the paired design is decisive here
    same = paired_ratio_difference_ci(a, np.ones(n), a, np.ones(n), n_boot=200, seed=1)
    assert same["estimate"] == 0 and same["lo"] == same["hi"] == 0
    # questions unscored in either run are dropped from both
    den_a = np.ones(n)
    den_a[:50] = 0
    cut = paired_ratio_difference_ci(a, den_a, b, np.ones(n), n_boot=200, seed=1)
    assert cut["n_questions"] == 50
    short = paired_ratio_difference_ci(a[:5], np.ones(5), b[:5], np.ones(5))
    assert short["lo"] is None and "fewer than" in short["reason"]


def test_mcnemar_exact_values():
    # a right/b wrong on 8 questions, reverse on 2: n=10, k=2, tail = 1+10+45 = 56, p = 112/1024
    a = [True] * 8 + [False] * 2 + [True] * 5
    b = [False] * 8 + [True] * 2 + [True] * 5
    r = mcnemar_exact(a, b)
    assert (r["a_only_correct"], r["b_only_correct"], r["n_discordant"]) == (8, 2, 10)
    assert r["p_value"] == pytest.approx(112 / 1024)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0  # no discordant pairs
    assert mcnemar_exact([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)["p_value"] == 1.0
    big = mcnemar_exact([True] * 3000, [False] * 3000)  # exact arithmetic never overflows
    assert 0.0 <= big["p_value"] < 1e-100
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])
