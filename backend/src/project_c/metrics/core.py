"""Pure scientific observables (independent of storage, API and inference).

Conventions
-----------
* An answer of ``None`` denotes an *invalid* response (generation error or parse failure).
  Invalid responses never vote and are excluded from entropy/consensus; they are counted
  separately everywhere.
* Correctness flags are ``True``/``False``, or ``None`` when invalid or when no ground
  truth is available.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence

import numpy as np

TieBreak = str  # "seeded_random" | "lexicographic" | "first"


def individual_accuracy(correct: Sequence[bool | None]) -> dict[str, float | int | None]:
    """Fraction of *valid* responses that are correct, plus the invalid count."""
    valid = [c for c in correct if c is not None]
    n_correct = sum(1 for c in valid if c)
    return {
        "n_total": len(correct),
        "n_valid": len(valid),
        "n_invalid": len(correct) - len(valid),
        "n_correct": n_correct,
        "accuracy": n_correct / len(valid) if valid else None,
    }


def majority_vote(
    answers: Sequence[str | None],
    tie_break: TieBreak = "seeded_random",
    rng: random.Random | None = None,
) -> tuple[str | None, bool]:
    """Plurality answer among valid answers and whether a tie had to be broken.

    Tie-breaking policy:
      * ``seeded_random``: uniform choice among tied answers (sorted for determinism) using
        the supplied seeded RNG;
      * ``lexicographic``: smallest canonical answer string;
      * ``first``: the tied answer that appears first in agent order.
    Returns ``(None, False)`` when there are no valid answers.
    """
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, False
    counts = Counter(valid)
    top = max(counts.values())
    tied = [a for a, c in counts.items() if c == top]
    if len(tied) == 1:
        return tied[0], False
    if tie_break == "lexicographic":
        return min(tied), True
    if tie_break == "first":
        return next(a for a in valid if a in tied), True
    if rng is None:
        raise ValueError("seeded_random tie-breaking requires an rng")
    return rng.choice(sorted(tied)), True


def shannon_entropy(labels: Sequence[object]) -> float:
    """Shannon entropy (bits) of the empirical distribution of ``labels``."""
    n = len(labels)
    if n == 0:
        return 0.0
    h = -sum((c / n) * math.log2(c / n) for c in Counter(labels).values())
    return h + 0.0  # normalise -0.0


def answer_entropy(answers: Sequence[str | None]) -> float | None:
    valid = [a for a in answers if a is not None]
    return shannon_entropy(valid) if valid else None


def consensus(answers: Sequence[str | None]) -> float | None:
    """Fraction of valid agents selecting the modal answer."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    return max(Counter(valid).values()) / len(valid)


def is_erroneous_consensus(
    answers: Sequence[str | None], truth: str | None, threshold: float = 1.0
) -> bool | None:
    """Whether at least ``threshold`` of *all* agents agree on one incorrect answer.

    ``threshold=1.0`` is unanimity (every agent valid, identical and incorrect); lower values
    give near-consensus variants. Invalid responses count in the denominator. Returns ``None``
    when ground truth (canonical form) is unavailable.
    """
    if truth is None:
        return None
    n = len(answers)
    counts = Counter(a for a in answers if a is not None)
    return any(a != truth and c / n >= threshold for a, c in counts.items()) if n else False


def transition_label(prev: bool | None, curr: bool | None) -> str:
    if prev is None or curr is None:
        return "invalid"
    if not prev and curr:
        return "correction"
    if prev and not curr:
        return "corruption"
    return "stay_correct" if prev else "stay_incorrect"


def correction_corruption(
    prev: Sequence[bool | None], curr: Sequence[bool | None]
) -> dict[str, float | int | None]:
    """Round-to-round transition probabilities with explicit denominators.

    ``p_correction = P(correct at t | incorrect at t-1)``;
    ``p_corruption = P(incorrect at t | correct at t-1)``. Transitions where either end is
    invalid are counted separately and excluded from both denominators.
    """
    counts = Counter(transition_label(p, c) for p, c in zip(prev, curr, strict=True))
    n_prev_incorrect = counts["correction"] + counts["stay_incorrect"]
    n_prev_correct = counts["corruption"] + counts["stay_correct"]
    return {
        "n_correction": counts["correction"],
        "n_corruption": counts["corruption"],
        "n_stay_correct": counts["stay_correct"],
        "n_stay_incorrect": counts["stay_incorrect"],
        "n_invalid_transitions": counts["invalid"],
        "denominator_prev_incorrect": n_prev_incorrect,
        "denominator_prev_correct": n_prev_correct,
        "p_correction": counts["correction"] / n_prev_incorrect if n_prev_incorrect else None,
        "p_corruption": counts["corruption"] / n_prev_correct if n_prev_correct else None,
    }


def family_entropy(families: Sequence[str]) -> float:
    """Population heterogeneity: Shannon entropy (bits) of the model-family composition."""
    return shannon_entropy(list(families))


def correctness_correlation(
    x: Sequence[bool | None], y: Sequence[bool | None], min_shared: int = 2
) -> tuple[float | None, int]:
    """Pearson (phi) correlation of two agents' correctness indicators across questions.

    Only questions where *both* responses are valid are used; the number of such questions is
    returned. The correlation is undefined (``None``) with fewer than ``min_shared`` shared
    questions or when either agent's indicator has zero variance on them (e.g. an agent that is
    always right), because 0/0 carries no information and must not be reported as 0 or 1.
    """
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    n = len(pairs)
    if n < min_shared:
        return None, n
    a = np.array([p[0] for p in pairs], dtype=float)
    b = np.array([p[1] for p in pairs], dtype=float)
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float((da**2).sum()) * float((db**2).sum()))
    if denom == 0.0:
        return None, n
    return float((da * db).sum() / denom), n


def pairwise_error_correlation(
    correct: Sequence[Sequence[bool | None]],
    families: Sequence[str] | None = None,
    min_shared: int = 2,
) -> dict[str, object]:
    """Agent-by-agent correlation of correctness across questions (one benchmark round).

    ``correct[a][q]`` is agent ``a``'s correctness on question ``q`` (``None`` = invalid).
    Correlating correctness is equivalent to correlating errors (``corr(1-x, 1-y) = corr(x, y)``).
    A high positive mean means agents tend to fail on the same questions, which limits what
    voting can gain; the within-family / cross-family means test whether heterogeneity helps.
    Undefined pairs are excluded from the means and counted.
    """
    n = len(correct)
    matrix: list[list[float | None]] = [[None] * n for _ in range(n)]
    shared: list[list[int]] = [[0] * n for _ in range(n)]
    within: list[float] = []
    cross: list[float] = []
    upper: list[float] = []
    n_undefined = 0
    for i in range(n):
        for j in range(i, n):
            r, m = correctness_correlation(correct[i], correct[j], min_shared)
            matrix[i][j] = matrix[j][i] = r
            shared[i][j] = shared[j][i] = m
            if i == j:
                continue
            if r is None:
                n_undefined += 1
                continue
            upper.append(r)
            if families is not None:
                (within if families[i] == families[j] else cross).append(r)

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "matrix": matrix,
        "n_shared_questions": shared,
        "mean": mean(upper),
        "mean_within_family": mean(within),
        "mean_cross_family": mean(cross),
        "n_pairs_defined": len(upper),
        "n_pairs_undefined": n_undefined,
        "n_pairs_within_family": len(within),
        "n_pairs_cross_family": len(cross),
    }
