"""Comparison of stored runs: aligned series, paired differences and compute-matched points.

Everything here is derived from each run's ``metrics.json`` (recomputed from the trajectory when
absent), so comparisons are reproducible from the stored results alone.

Conventions
-----------
* *Headline accuracy* of a run is the plurality vote of the whole population at its final round;
  for the independent conditions that vote pools every sample drawn so far.
* Paired differences use only questions present (and scored) in **both** runs, and are
  reported as ``run - reference``; a positive value favours the run.
* Equal call counts are not equal compute. ``compute_matched`` therefore reports, for an
  independent-sampling run, the accuracy at the sample budget closest to (but not above) the
  reference's total generation calls **and** the one closest to its total tokens, together with
  the achieved budget ratios, so a residual mismatch is visible rather than hidden.
"""

from __future__ import annotations

from typing import Any

from project_c.metrics.summary import INDEPENDENT_CONDITIONS, compute_run_metrics
from project_c.metrics.uncertainty import mcnemar_exact, paired_ratio_difference_ci
from project_c.storage.store import RunStore
from project_c.utils.seeding import derive_seed

SERIES_KEYS = (
    "individual_accuracy",
    "collective_accuracy",
    "pooled_vote_accuracy",
    "mean_answer_entropy",
    "mean_consensus",
    "erroneous_consensus",
    "p_correction",
    "p_corruption",
    "mean_error_correlation",
)


def _metrics(store: RunStore, run_id: str) -> dict[str, Any]:
    stored = store.read_metrics(run_id)
    if stored is not None and "headline" in stored:  # written by this metrics version
        return stored
    return compute_run_metrics(
        store.read_config(run_id), store.read_questions(run_id), store.read_rounds(run_id)
    )


def _series_point(r: dict[str, Any]) -> dict[str, Any]:
    ci = r["ci"]
    pooled = r.get("pooled_vote")
    ec = r.get("error_correlation") or {}
    return {
        "round": r["round"],
        "n_questions": r["n_questions"],
        "individual_accuracy": r["individual"]["accuracy"],
        "individual_accuracy_ci": [
            ci["individual_accuracy"]["lo"],
            ci["individual_accuracy"]["hi"],
        ],
        "collective_accuracy": r["collective"]["accuracy"],
        "collective_accuracy_ci": [
            ci["collective_accuracy"]["lo"],
            ci["collective_accuracy"]["hi"],
        ],
        "pooled_vote_accuracy": pooled["accuracy"] if pooled else None,
        "pooled_vote_accuracy_ci": [pooled["ci"]["lo"], pooled["ci"]["hi"]] if pooled else None,
        "mean_answer_entropy": r["mean_answer_entropy"],
        "mean_consensus": r["mean_consensus"],
        "erroneous_consensus": r["erroneous_consensus"]["frequency"],
        "erroneous_consensus_ci": [
            ci["erroneous_consensus"]["lo"],
            ci["erroneous_consensus"]["hi"],
        ],
        "p_correction": (r["transitions"] or {}).get("p_correction"),
        "p_correction_ci": [ci["p_correction"]["lo"], ci["p_correction"]["hi"]],
        "p_corruption": (r["transitions"] or {}).get("p_corruption"),
        "p_corruption_ci": [ci["p_corruption"]["lo"], ci["p_corruption"]["hi"]],
        "mean_error_correlation": ec.get("mean"),
        "mean_error_correlation_cross_family": ec.get("mean_cross_family"),
        "mean_error_correlation_within_family": ec.get("mean_within_family"),
        "parser_coverage": r["parser_coverage"],
        "cumulative_calls": r["cumulative"]["calls"],
        "cumulative_tokens": r["cumulative"]["tokens"],
    }


def _headline_flags(m: dict[str, Any], round_: int) -> dict[str, bool]:
    """Per-question correctness of the population's vote at ``round_`` (scored questions only)."""
    key = "pooled_vote_correct" if m["condition"] in INDEPENDENT_CONDITIONS else "majority_correct"
    out: dict[str, bool] = {}
    for qid, rows in m["per_question"].items():
        for row in rows:
            if row["round"] == round_ and row[key] is not None:
                out[qid] = bool(row[key])
    return out


def _individual_counts(m: dict[str, Any], round_: int) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for qid, rows in m["per_question"].items():
        for row in rows:
            if row["round"] == round_ and row["majority_correct"] is not None:
                out[qid] = (float(row["n_correct"]), float(row["n_valid"]))
    return out


def _paired(
    a: dict[str, bool], b: dict[str, bool], *, n_boot: int, level: float, seed: int, min_q: int
) -> dict[str, Any]:
    """``a - b`` on shared questions: bootstrap CI of the accuracy difference + exact McNemar."""
    shared = sorted(set(a) & set(b))
    av = [float(a[q]) for q in shared]
    bv = [float(b[q]) for q in shared]
    ones = [1.0] * len(shared)
    diff = paired_ratio_difference_ci(
        av, ones, bv, ones, n_boot=n_boot, level=level, seed=seed, min_questions=min_q
    )
    return {
        "difference": diff,
        "mcnemar": mcnemar_exact([a[q] for q in shared], [b[q] for q in shared]),
        "accuracy_a": sum(av) / len(av) if av else None,
        "accuracy_b": sum(bv) / len(bv) if bv else None,
    }


def _matched_point(m: dict[str, Any], key: str, budget: float) -> dict[str, Any]:
    """Pooled-vote accuracy at the largest sample count whose cumulative ``key`` <= ``budget``."""
    best = None
    for r in m["rounds"]:
        if r["cumulative"][key] <= budget and r["pooled_vote"] is not None:
            best = r
    if best is None:
        return {"matched_on": key, "reason": f"even one sample per agent exceeds the {key} budget"}
    pv = best["pooled_vote"]
    ratio = best["cumulative"][key] / budget if budget else None
    exhausted = best is m["rounds"][-1] and ratio is not None and ratio < 0.9
    return {
        "matched_on": key,
        "round": best["round"],
        "samples_per_agent": pv["samples_per_agent"],
        "cumulative_calls": best["cumulative"]["calls"],
        "cumulative_tokens": best["cumulative"]["tokens"],
        "budget_ratio": ratio,
        "accuracy": pv["accuracy"],
        "ci": pv["ci"],
        # The control ran out of samples before reaching the reference budget: the matched
        # point under-spends. Re-run it with a larger `dynamics.rounds` to match.
        "under_budget": exhausted,
    }


def compare_runs(
    store: RunStore, run_ids: list[str], reference: str | None = None
) -> dict[str, Any]:
    if len(run_ids) < 1:
        raise ValueError("select at least one run")
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run ids must be unique")
    reference = reference or run_ids[0]
    if reference not in run_ids:
        raise ValueError("the reference run must be one of the compared runs")

    runs: dict[str, dict[str, Any]] = {}
    for rid in run_ids:
        row = store.get_run(rid)
        if row is None:
            raise KeyError(rid)
        m = _metrics(store, rid)
        manifest = store.read_manifest(rid)
        cfg = row["config"]
        bench = manifest.get("benchmark", {})
        runs[rid] = {"row": row, "m": m, "bench": bench, "cfg": cfg}

    warnings: list[str] = []
    ref = runs[reference]
    shared_ids = set.intersection(*(set(r["bench"].get("question_ids", [])) for r in runs.values()))
    for rid, r in runs.items():
        if r["row"]["status"] != "completed":
            warnings.append(f"{rid} is {r['row']['status']}: metrics cover completed rounds only")
        b, rb = r["bench"], ref["bench"]
        if (b.get("name"), b.get("split"), b.get("revision")) != (
            rb.get("name"),
            rb.get("split"),
            rb.get("revision"),
        ):
            warnings.append(
                f"{rid} uses a different benchmark/split/revision than the reference; "
                "paired differences are not computed for it"
            )
        elif set(b.get("question_ids", [])) != set(rb.get("question_ids", [])):
            warnings.append(
                f"{rid} was run on a different question set than the reference; paired "
                f"statistics use the {len(shared_ids)} shared questions"
            )

    ref_m = ref["m"]
    ref_final = ref_m["final_round"]
    ref_totals = {"calls": ref_m["total_calls"], "tokens": ref_m["total_tokens"]}
    out_runs = []
    for rid, r in runs.items():
        m, cfg = r["m"], r["cfg"]
        an = m["analysis"]
        final_round = m["final_round"]
        n_boot, level, min_q = (
            an["bootstrap_samples"],
            an["confidence_level"],
            an["min_questions_for_ci"],
        )
        final = m["rounds"][-1] if m["rounds"] else None
        entry: dict[str, Any] = {
            "id": rid,
            "name": r["row"]["name"],
            "status": r["row"]["status"],
            "condition": m["condition"],
            "n_agents": m["n_agents"],
            "n_questions": m["n_questions"],
            "rounds": cfg["dynamics"]["rounds"],
            "topology": r["row"]["topology"]
            if m["condition"] == "debate"
            else "none (no communication)",
            "benchmark": r["bench"].get("name"),
            "models": r["row"]["model_composition"],
            "family_entropy_bits": m["family_composition_entropy_bits"],
            "temperature": cfg["dynamics"]["temperature"],
            "headline": m["headline"],
            "final_individual": (
                {
                    "accuracy": final["individual"]["accuracy"],
                    "ci": final["ci"]["individual_accuracy"],
                }
                if final
                else None
            ),
            "total_calls": m["total_calls"],
            "total_tokens": m["total_tokens"],
            "tokens_per_call": m["total_tokens"] / m["total_calls"] if m["total_calls"] else None,
            "calls_vs_reference": (
                m["total_calls"] / ref_totals["calls"] if ref_totals["calls"] else None
            ),
            "tokens_vs_reference": (
                m["total_tokens"] / ref_totals["tokens"] if ref_totals["tokens"] else None
            ),
            "series": [_series_point(x) for x in m["rounds"]],
        }
        # Gain of the final population vote over the same run's round-0 vote (paired on questions).
        if final_round:
            seed = derive_seed(cfg["seed"], "paired_gain", rid)
            f0 = {
                q: bool(rows[0]["majority_correct"])
                for q, rows in m["per_question"].items()
                if rows and rows[0]["round"] == 0 and rows[0]["majority_correct"] is not None
            }
            entry["gain_over_round0"] = _paired(
                _headline_flags(m, final_round),
                f0,
                n_boot=n_boot,
                level=level,
                seed=seed,
                min_q=min_q,
            )
        if rid != reference and final_round is not None and ref_final is not None:
            comparable = (
                r["bench"].get("name"),
                r["bench"].get("split"),
                r["bench"].get("revision"),
            ) == (
                ref["bench"].get("name"),
                ref["bench"].get("split"),
                ref["bench"].get("revision"),
            )
            if comparable:
                seed = derive_seed(cfg["seed"], "paired_vs", reference, rid)
                entry["vs_reference"] = _paired(
                    _headline_flags(m, final_round),
                    _headline_flags(ref_m, ref_final),
                    n_boot=n_boot, level=level, seed=seed, min_q=min_q,
                )  # fmt: skip
                ia, ib = _individual_counts(m, final_round), _individual_counts(ref_m, ref_final)
                shared = sorted(set(ia) & set(ib))
                entry["vs_reference"]["individual_difference"] = paired_ratio_difference_ci(
                    [ia[q][0] for q in shared], [ia[q][1] for q in shared],
                    [ib[q][0] for q in shared], [ib[q][1] for q in shared],
                    n_boot=n_boot, level=level, seed=seed + 1, min_questions=min_q,
                )  # fmt: skip
                if m["condition"] in INDEPENDENT_CONDITIONS:
                    entry["compute_matched"] = {
                        "reference_total_calls": ref_totals["calls"],
                        "reference_total_tokens": ref_totals["tokens"],
                        "calls": _matched_point(m, "calls", ref_totals["calls"]),
                        "tokens": _matched_point(m, "tokens", ref_totals["tokens"]),
                    }
        out_runs.append(entry)

    return {
        "reference": reference,
        "runs": out_runs,
        "n_shared_questions": len(shared_ids),
        "warnings": warnings,
    }
