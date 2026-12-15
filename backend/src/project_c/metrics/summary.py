"""Aggregate per-round metrics (with uncertainty) over a run's trajectory records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from project_c.evaluation.answers import canonical_truth
from project_c.metrics import core
from project_c.metrics.uncertainty import cluster_ratio_ci
from project_c.schemas.config import ExperimentConfig
from project_c.schemas.records import RoundRecord
from project_c.utils.seeding import derive_rng, derive_seed

INDEPENDENT_CONDITIONS = ("independent", "independent_matched")
INTERACTIVE_CONDITIONS = ("debate", "private_revision")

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
    "near_consensus": "As erroneous_consensus, but at least the stated share of ALL agents "
    "(invalid responses count in the denominator) agree on one incorrect answer.",
    "p_correction": "P(correct at t | incorrect at t-1) over agent-question pairs with valid "
    "responses at both rounds. Defined for debate and private_revision only.",
    "p_corruption": "P(incorrect at t | correct at t-1), same denominator convention.",
    "error_correlation": "Pearson (phi) correlation between two agents' correctness indicators "
    "across questions where both responses are valid, per round. Undefined (null) when fewer "
    "than 2 shared questions or either agent has zero variance. 'mean' averages the defined "
    "off-diagonal pairs; within/cross-family means split them by model family.",
    "pooled_vote": "Independent conditions only. Plurality vote over every response of every "
    "agent from samples 0..t (n_agents x (t+1) votes per question). With t = rounds this uses "
    "exactly the generation calls of a debate with the same population and rounds.",
    "compute": "Cumulative generation calls and provider-reported tokens through each round. "
    "Equal call counts are not equal compute: compare tokens as well (see runs comparison).",
    "confidence_intervals": "Percentile bootstrap over QUESTIONS (not responses): whole questions "
    "are resampled with replacement and the pooled statistic recomputed. Not reported when "
    "fewer than analysis.min_questions_for_ci questions contribute.",
}


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def question_truth(question: dict[str, Any]) -> str | None:
    """Canonical ground truth of a stored question (format-aware: letters stay upper-case)."""
    gt = question.get("ground_truth")
    return canonical_truth(gt, question.get("answer_format", "numeric")) if gt else None


def compute_run_metrics(
    config: ExperimentConfig,
    questions: list[dict[str, Any]],
    records: list[RoundRecord],
) -> dict[str, Any]:
    condition = config.dynamics.condition
    an = config.analysis
    thresholds = config.aggregation.near_consensus_thresholds
    truth = {q["id"]: question_truth(q) for q in questions}
    by_round: dict[int, dict[str, RoundRecord]] = defaultdict(dict)
    for rec in records:
        by_round[rec.round][rec.question_id] = rec

    def ci(label: str, r: int, num: Sequence[float], den: Sequence[float]) -> dict[str, Any]:
        return cluster_ratio_ci(
            num,
            den,
            n_boot=an.bootstrap_samples,
            level=an.confidence_level,
            seed=derive_seed(config.seed, "bootstrap", label, r),
            min_questions=an.min_questions_for_ci,
        )

    rounds_out: list[dict[str, Any]] = []
    per_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cum_calls = cum_tokens = 0
    pooled_answers: dict[str, list[str | None]] = defaultdict(list)  # independent conditions

    for r in sorted(by_round):
        recs = by_round[r]
        all_correct: list[bool | None] = []
        fam_correct: dict[str, list[bool | None]] = defaultdict(list)
        entropies: list[float] = []
        consensuses: list[float] = []
        maj_scored = maj_correct = no_valid = ties = 0
        ec_scored = ec_count = 0
        near_count = dict.fromkeys(thresholds, 0)
        prev_flags: list[bool | None] = []
        curr_flags: list[bool | None] = []
        n_answers_total = n_answers_valid = 0
        in_tok = out_tok = missing_usage = n_calls = 0
        latency = 0.0
        # per-question vectors (resampling units) for the bootstrap
        v_ind: list[tuple[float, float]] = []
        v_col: list[tuple[float, float]] = []
        v_ec: list[tuple[float, float]] = []
        v_corr: list[tuple[float, float]] = []
        v_corrupt: list[tuple[float, float]] = []
        v_ent: list[tuple[float, float]] = []
        v_con: list[tuple[float, float]] = []
        v_pool: list[tuple[float, float]] = []
        pool_correct = pool_scored = pool_ties = pool_no_valid = 0
        agent_flags: dict[str, list[bool | None]] = defaultdict(list)
        agent_family: dict[str, str] = {}

        for qid, rec in recs.items():
            answers = [t.answer for t in rec.agents]
            flags = [t.correct for t in rec.agents]
            t_q = truth.get(qid)
            has_truth = t_q is not None
            n_answers_total += len(answers)
            n_answers_valid += sum(1 for a in answers if a is not None)
            q_corr = q_corrupt = q_prev_inc = q_prev_cor = 0
            for t in rec.agents:
                if has_truth:  # accuracy is only defined for questions with ground truth
                    all_correct.append(t.correct)  # None marks an invalid response
                    fam_correct[t.family].append(t.correct)
                    agent_flags[t.agent_id].append(t.correct)
                    agent_family[t.agent_id] = t.family
                n_calls += 1
                latency += t.latency_s
                if t.input_tokens is None or t.output_tokens is None:
                    missing_usage += 1
                in_tok += t.input_tokens or 0
                out_tok += t.output_tokens or 0
                if r > 0 and has_truth and condition in INTERACTIVE_CONDITIONS:
                    prev_flags.append(t.previous_correct)
                    curr_flags.append(t.correct)
                    label = core.transition_label(t.previous_correct, t.correct)
                    q_corr += label == "correction"
                    q_corrupt += label == "corruption"
                    q_prev_inc += label in ("correction", "stay_incorrect")
                    q_prev_cor += label in ("corruption", "stay_correct")

            ent = core.answer_entropy(answers)
            con = core.consensus(answers)
            if ent is not None:
                entropies.append(ent)
                v_ent.append((ent, 1.0))
            if con is not None:
                consensuses.append(con)
                v_con.append((con, 1.0))

            winner, tied = core.majority_vote(
                answers,
                config.aggregation.tie_break,
                derive_rng(config.seed, "tie_break", qid, r),
            )
            ties += int(tied)
            majority_correct: bool | None = None
            ec: bool | None = None
            if has_truth:
                maj_scored += 1
                if winner is None:
                    no_valid += 1
                    majority_correct = False
                else:
                    majority_correct = winner == t_q
                    maj_correct += int(majority_correct)
                ec = bool(core.is_erroneous_consensus(answers, t_q))
                ec_scored += 1
                ec_count += int(ec)
                for thr in thresholds:
                    near_count[thr] += int(bool(core.is_erroneous_consensus(answers, t_q, thr)))
                n_valid_q = sum(1 for f in flags if f is not None)
                v_ind.append((float(sum(1 for f in flags if f)), float(n_valid_q)))
                v_col.append((float(majority_correct), 1.0))
                v_ec.append((float(ec), 1.0))
                if q_prev_inc:
                    v_corr.append((float(q_corr), float(q_prev_inc)))
                if q_prev_cor:
                    v_corrupt.append((float(q_corrupt), float(q_prev_cor)))

            pooled_correct: bool | None = None
            if condition in INDEPENDENT_CONDITIONS:
                pooled_answers[qid].extend(answers)
                if len(pooled_answers[qid]) == len(answers) * (r + 1):  # complete prefix
                    if r == 0:
                        p_win, p_tied = winner, tied  # same vote as the collective metric
                    else:
                        p_win, p_tied = core.majority_vote(
                            pooled_answers[qid],
                            config.aggregation.tie_break,
                            derive_rng(config.seed, "tie_break", qid, r, "pooled"),
                        )
                    pool_ties += int(p_tied)
                    if has_truth:
                        pool_scored += 1
                        if p_win is None:
                            pool_no_valid += 1
                            pooled_correct = False
                        else:
                            pooled_correct = p_win == t_q
                        pool_correct += int(bool(pooled_correct))
                        v_pool.append((float(pooled_correct), 1.0))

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
                    "erroneous_consensus": ec,
                    "n_correction": q_corr if r > 0 else None,
                    "n_corruption": q_corrupt if r > 0 else None,
                    "n_prev_incorrect": q_prev_inc if r > 0 else None,
                    "n_prev_correct": q_prev_cor if r > 0 else None,
                    "pooled_vote_correct": pooled_correct,
                }
            )

        cum_calls += n_calls
        cum_tokens += in_tok + out_tok
        ind = core.individual_accuracy(all_correct)
        agent_ids = list(agent_flags)
        corr_summary = (
            core.pairwise_error_correlation(
                [agent_flags[a] for a in agent_ids], [agent_family[a] for a in agent_ids]
            )
            if len(agent_ids) >= 2
            else None
        )
        if corr_summary is not None:
            corr_summary["agents"] = agent_ids
            corr_summary["n_questions"] = len(agent_flags[agent_ids[0]])

        def col(pairs: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
            return [p[0] for p in pairs], [p[1] for p in pairs]

        pooled_block = None
        if condition in INDEPENDENT_CONDITIONS:
            pooled_block = {
                "samples_per_agent": r + 1,
                "votes_per_question": len(recs[next(iter(recs))].agents) * (r + 1),
                "n_scored": pool_scored,
                "n_correct": pool_correct,
                "accuracy": pool_correct / pool_scored if pool_scored else None,
                "n_no_valid_vote": pool_no_valid,
                "n_ties_broken": pool_ties,
                "ci": ci("pooled_vote", r, *col(v_pool)),
            }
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
                "pooled_vote": pooled_block,
                "mean_answer_entropy": _mean(entropies),
                "mean_consensus": _mean(consensuses),
                "erroneous_consensus": {
                    "n_scored": ec_scored,
                    "n": ec_count,
                    "frequency": ec_count / ec_scored if ec_scored else None,
                },
                "near_consensus": {
                    str(thr): {
                        "threshold": thr,
                        "n_scored": ec_scored,
                        "n": near_count[thr],
                        "frequency": near_count[thr] / ec_scored if ec_scored else None,
                    }
                    for thr in thresholds
                },
                "transitions": core.correction_corruption(prev_flags, curr_flags)
                if r > 0 and condition in INTERACTIVE_CONDITIONS
                else None,
                "error_correlation": corr_summary,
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
                "cumulative": {"calls": cum_calls, "tokens": cum_tokens},
                "latency_s": latency,
                "ci": {
                    "individual_accuracy": ci("individual", r, *col(v_ind)),
                    "collective_accuracy": ci("collective", r, *col(v_col)),
                    "erroneous_consensus": ci("erroneous_consensus", r, *col(v_ec)),
                    "p_correction": ci("p_correction", r, *col(v_corr)),
                    "p_corruption": ci("p_corruption", r, *col(v_corrupt)),
                    "mean_answer_entropy": ci("entropy", r, *col(v_ent)),
                    "mean_consensus": ci("consensus", r, *col(v_con)),
                },
            }
        )

    total_tokens = sum(r["tokens"]["total"] for r in rounds_out)
    total_calls = sum(r["tokens"]["calls"] for r in rounds_out)
    final = rounds_out[-1] if rounds_out else None
    headline: dict[str, Any] | None = None
    if final is not None:
        if final["pooled_vote"] is not None:
            headline = {
                "metric": "pooled_vote_accuracy",
                "value": final["pooled_vote"]["accuracy"],
                "ci": final["pooled_vote"]["ci"],
            }
        else:
            headline = {
                "metric": "collective_accuracy",
                "value": final["collective"]["accuracy"],
                "ci": final["ci"]["collective_accuracy"],
            }
    return {
        "definitions": DEFINITIONS,
        "condition": condition,
        "analysis": an.model_dump(mode="json"),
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
        # Headline = plurality vote of the whole population at the final round; for independent
        # conditions the vote pools every sample drawn so far (call-matched to a debate).
        "headline": headline,
        "final_collective_accuracy": headline["value"] if headline else None,
        "final_individual_accuracy": final["individual"]["accuracy"] if final else None,
    }
