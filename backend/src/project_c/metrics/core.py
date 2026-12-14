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
