"""Statistical uncertainty for benchmark metrics (question-level bootstrap, exact paired tests).

Why the *question* is the resampling unit
-----------------------------------------
Agents answering the same question are not independent observations (they share the question's
difficulty, and in a debate they share each other's messages). Treating the ``n_agents x
n_questions`` responses as exchangeable would understate uncertainty by a large factor. Every
interval here therefore resamples whole questions with replacement (a cluster bootstrap) and
recomputes the *ratio-of-sums* statistic the point estimate uses, so the interval is consistent
with the pooled estimate it surrounds.

* ``cluster_ratio_ci``     CI for ``sum(num) / sum(den)`` over questions (accuracy, correction
                           probability, erroneous-consensus frequency, mean entropy, ...).
* ``paired_ratio_difference_ci``  CI for the difference between two such statistics measured on
                           the *same* questions (two conditions, or two rounds of one run).
* ``mcnemar_exact``        exact two-sided sign test for paired binary outcomes.

Intervals are percentile bootstrap intervals and are **not reported** (``lo = hi = None`` with a
``reason``) when there are too few questions or the statistic is undefined, rather than being
fabricated. Seeds are explicit, so the same inputs always give the same interval.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

METHOD = "question_bootstrap_percentile"
_MAX_CELLS = 4_000_000  # bound the (resamples x questions) index matrix held in memory


def _empty(
    n_clusters: int, n_boot: int, level: float, reason: str, estimate=None
) -> dict[str, Any]:
    return {
        "estimate": estimate,
        "lo": None,
        "hi": None,
        "n_questions": n_clusters,
        "n_boot": n_boot,
        "level": level,
        "method": METHOD,
        "reason": reason,
    }


def _resample_indices(n: int, n_boot: int, seed: int):
    """Yield blocks of bootstrap index matrices (deterministic for fixed ``n``/``n_boot``/seed)."""
    rng = np.random.default_rng(seed)
    block = max(1, _MAX_CELLS // max(n, 1))
    done = 0
    while done < n_boot:
        rows = min(block, n_boot - done)
        yield rng.integers(0, n, size=(rows, n))
        done += rows


def _percentile_interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(samples, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def cluster_ratio_ci(
    num: Sequence[float],
    den: Sequence[float],
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    min_questions: int = 10,
) -> dict[str, Any]:
    """Percentile bootstrap CI of ``sum(num)/sum(den)``, resampling questions.

    Questions with ``den == 0`` carry no information and are dropped (so ``n_questions`` counts
    questions that contribute). ``estimate`` is always returned when defined, even if no interval.
    """
    num_a = np.asarray(num, dtype=float)
    den_a = np.asarray(den, dtype=float)
    keep = den_a > 0
    num_a, den_a = num_a[keep], den_a[keep]
    n = int(num_a.size)
    if n == 0:
        return _empty(0, n_boot, level, "no scored observations")
    estimate = float(num_a.sum() / den_a.sum())
    if n < min_questions:
        return _empty(n, n_boot, level, f"fewer than {min_questions} questions", estimate)
    samples = np.concatenate(
        [
            num_a[idx].sum(axis=1) / den_a[idx].sum(axis=1)
            for idx in _resample_indices(n, n_boot, seed)
        ]
    )
    lo, hi = _percentile_interval(samples, level)
    return {
        "estimate": estimate,
        "lo": lo,
        "hi": hi,
        "n_questions": n,
        "n_boot": n_boot,
        "level": level,
        "method": METHOD,
        "reason": None,
    }


def paired_ratio_difference_ci(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    min_questions: int = 10,
) -> dict[str, Any]:
    """CI of ``ratio_a - ratio_b`` on questions measured under both conditions.

    The four arrays are aligned per question. Questions where *either* denominator is zero are
    dropped from both sides, so the two statistics are computed on identical questions.
    ``estimate > 0`` means condition ``a`` scores higher. ``p_boot_nonpositive`` is the share of
    resamples with a difference <= 0 (a descriptive bootstrap tail share, not a hypothesis test).
    """
    na, da = np.asarray(num_a, float), np.asarray(den_a, float)
    nb, db = np.asarray(num_b, float), np.asarray(den_b, float)
    keep = (da > 0) & (db > 0)
    na, da, nb, db = na[keep], da[keep], nb[keep], db[keep]
    n = int(na.size)
    if n == 0:
        return {
            **_empty(0, n_boot, level, "no shared scored questions"),
            "p_boot_nonpositive": None,
        }
    estimate = float(na.sum() / da.sum() - nb.sum() / db.sum())
    if n < min_questions:
        out = _empty(n, n_boot, level, f"fewer than {min_questions} shared questions", estimate)
        return {**out, "p_boot_nonpositive": None}
    diffs = np.concatenate(
        [
            na[idx].sum(axis=1) / da[idx].sum(axis=1) - nb[idx].sum(axis=1) / db[idx].sum(axis=1)
            for idx in _resample_indices(n, n_boot, seed)
        ]
    )
    lo, hi = _percentile_interval(diffs, level)
    return {
        "estimate": estimate,
        "lo": lo,
        "hi": hi,
        "n_questions": n,
        "n_boot": n_boot,
        "level": level,
        "method": METHOD,
        "reason": None,
        "p_boot_nonpositive": float(np.mean(diffs <= 0.0)),
    }


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar (binomial sign) test for paired per-question correctness.

    Only discordant questions matter: ``a_only`` (a right, b wrong) vs ``b_only``. Under the null
    of equal accuracy each discordant question favours either side with probability 1/2.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError("paired outcomes must have equal length")
    a_only = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        p = min(1.0, 2 * tail / 2**n)  # exact integer arithmetic, no overflow
    return {
        "n_pairs": len(a_correct),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "n_discordant": n,
        "p_value": p,
    }
