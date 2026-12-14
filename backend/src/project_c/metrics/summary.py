"""Aggregate per-round metrics over a run's trajectory records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from project_c.evaluation.answers import normalize_answer
from project_c.metrics import core
from project_c.schemas.config import ExperimentConfig
from project_c.schemas.records import RoundRecord
from project_c.utils.seeding import derive_rng

DEFINITIONS = {
    "individual_accuracy": "Correct valid responses / valid responses, pooled over agents and "
    "questions. Invalid responses (errors, parse failures) are excluded and reported separately.",
    "parser_coverage": "Valid (parsed) responses / all responses.",
    "collective_accuracy": "Fraction of questions with ground truth whose plurality answer "
    "(valid answers only) is correct. Questions with no valid answer count as incorrect "
    "(n_no_valid_vote). Ties are broken per aggregation.tie_break.",
    "answer_entropy": "Shannon entropy (bits) of the empirical answer distribution across valid "
    "agents, averaged over questions.",
    "consensus": "Fraction of valid agents choosing the modal answer, averaged over questions.",
    "erroneous_consensus": "Fraction of scored questions on which all agents unanimously give "
    "the same incorrect answer. Invalid responses break unanimity.",
    "p_correction": "P(correct at t | incorrect at t-1) over agent-question pairs with valid "
    "responses at both rounds.",
    "p_corruption": "P(incorrect at t | correct at t-1), same denominator convention.",
}


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def compute_run_metrics(
    config: ExperimentConfig,
    questions: list[dict[str, Any]],
    records: list[RoundRecord],
) -> dict[str, Any]:
    truth = {
        q["id"]: normalize_answer(q["ground_truth"]) if q.get("ground_truth") else None
        for q in questions
    }
    by_round: dict[int, dict[str, RoundRecord]] = defaultdict(dict)
    for rec in records:
        by_round[rec.round][rec.question_id] = rec

    rounds_out: list[dict[str, Any]] = []
    per_question: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in sorted(by_round):
        recs = by_round[r]
        all_correct: list[bool | None] = []
        fam_correct: dict[str, list[bool | None]] = defaultdict(list)
        entropies: list[float] = []
        consensuses: list[float] = []
        maj_scored = maj_correct = no_valid = ties = 0
        ec_scored = ec_count = 0
        prev_flags: list[bool | None] = []
        curr_flags: list[bool | None] = []
        n_answers_total = n_answers_valid = 0
        in_tok = out_tok = missing_usage = n_calls = 0
        latency = 0.0

        for qid, rec in recs.items():
            answers = [t.answer for t in rec.agents]
            flags = [t.correct for t in rec.agents]
            has_truth = truth.get(qid) is not None
            n_answers_total += len(answers)
            n_answers_valid += sum(1 for a in answers if a is not None)
            for t in rec.agents:
                if has_truth:  # accuracy is only defined for questions with ground truth
                    all_correct.append(t.correct)  # None marks an invalid response
                    fam_correct[t.family].append(t.correct)
                n_calls += 1
                latency += t.latency_s
                if t.input_tokens is None or t.output_tokens is None:
                    missing_usage += 1
                in_tok += t.input_tokens or 0
                out_tok += t.output_tokens or 0
                if r > 0 and has_truth:
                    prev_flags.append(t.previous_correct)
                    curr_flags.append(t.correct)

            ent = core.answer_entropy(answers)
            con = core.consensus(answers)
            if ent is not None:
                entropies.append(ent)
            if con is not None:
                consensuses.append(con)

            winner, tied = core.majority_vote(
                answers,
                config.aggregation.tie_break,
                derive_rng(config.seed, "tie_break", qid, r),
            )
            ties += int(tied)
            majority_correct: bool | None = None
            if truth.get(qid) is not None:
                maj_scored += 1
                if winner is None:
                    no_valid += 1
                    majority_correct = False
                else:
                    majority_correct = winner == truth[qid]
                    maj_correct += int(majority_correct)
                ec = core.is_erroneous_consensus(answers, truth[qid])
                ec_scored += 1
                ec_count += int(bool(ec))

            per_question[qid].append(
                {
                    "round": r,
                    "majority_answer": winner,
                    "majority_correct": majority_correct,
                    "tie_broken": tied,
                    "entropy": ent,
                    "consensus": con,
                    "n_correct": sum(1 for f in flags if f),
                    "n_valid": sum(1 for a in answers if a is not None),
                    "n_agents": len(answers),
                }
            )

        ind = core.individual_accuracy(all_correct)
        rounds_out.append(
            {
                "round": r,
                "n_questions": len(recs),
                "individual": ind,
                "parser_coverage": (n_answers_valid / n_answers_total if n_answers_total else None),
                "collective": {
                    "n_scored": maj_scored,
                    "n_correct": maj_correct,
                    "accuracy": maj_correct / maj_scored if maj_scored else None,
                    "n_no_valid_vote": no_valid,
                    "n_ties_broken": ties,
                },
                "mean_answer_entropy": _mean(entropies),
                "mean_consensus": _mean(consensuses),
                "erroneous_consensus": {
                    "n_scored": ec_scored,
                    "n": ec_count,
                    "frequency": ec_count / ec_scored if ec_scored else None,
                },
                "transitions": core.correction_corruption(prev_flags, curr_flags)
                if r > 0
                else None,
                "by_family": {
                    fam: core.individual_accuracy(flags) for fam, flags in fam_correct.items()
                },
                "tokens": {
                    "input": in_tok,
                    "output": out_tok,
                    "total": in_tok + out_tok,
                    "calls": n_calls,
                    "calls_missing_usage": missing_usage,
                },
                "latency_s": latency,
            }
        )

    total_tokens = sum(r["tokens"]["total"] for r in rounds_out)
    total_calls = sum(r["tokens"]["calls"] for r in rounds_out)
    final = rounds_out[-1] if rounds_out else None
    return {
        "definitions": DEFINITIONS,
        "n_questions": len(questions),
        "n_agents": config.population.size,
        "family_composition_entropy_bits": (
            core.family_entropy([t.family for t in records[0].agents]) if records else None
        ),
        "rounds": rounds_out,
        "per_question": dict(per_question),
        "total_tokens": total_tokens,
        "total_calls": total_calls,
        "final_round": final["round"] if final else None,
        "final_collective_accuracy": final["collective"]["accuracy"] if final else None,
        "final_individual_accuracy": final["individual"]["accuracy"] if final else None,
    }
