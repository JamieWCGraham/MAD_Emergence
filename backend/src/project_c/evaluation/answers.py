"""Deterministic answer extraction, normalisation and correctness checking.

Methodological assumptions
--------------------------
* Models are instructed to finish with a line ``ANSWER: <value>``. Only the **last**
  such line (or, failing that, the last ``\\boxed{...}``) is used. No fallback to "the
  last number in the text" is attempted, so a response without an explicit final answer
  is reported as a *parse failure* rather than guessed at.
* Chain-of-thought emitted inside ``<think>...</think>`` blocks is stripped before
  parsing (raw text is always stored unmodified elsewhere).
* Numeric answers are canonicalised (thousands separators, currency symbols, trailing
  units, fractions and decimals all map to one canonical decimal string). Non-numeric
  answers fall back to a case/whitespace-normalised string.
* Multiple-choice benchmarks (``answer_format="choice"``, e.g. MMLU-Pro) use the same
  ``ANSWER:`` line, but the value must be a single option letter (``B``, ``(B)``, ``B.``,
  ``Option B``, ...) and is canonicalised to an upper-case letter. Free-text answers
  (e.g. the option's content instead of its letter) are reported as parse failures rather
  than guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Literal

AnswerFormat = Literal["numeric", "choice"]
CHOICE_LETTERS = "ABCDEFGHIJ"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(
    r"^[ \t>*_`#-]*ANSWER[ \t*_`]*[:：][ \t*_`]*(?P<ans>.*?)[ \t*_`]*$",
    re.IGNORECASE | re.MULTILINE,
)
_BOXED_RE = re.compile(r"\\boxed\{(?P<ans>[^{}]*)\}")
# A single option letter, optionally wrapped/prefixed: "B", "(B)", "B.", "B) text", "Option B".
# A bare letter followed by a space is rejected so English words ("A cat", "I think B") are
# never read as option letters.
_CHOICE_RE = re.compile(
    r"^(?:(?:option|choice|answer)\s*[:\-]?\s*)?[(\[]?(?P<letter>[A-J])(?:[)\].:]|$)", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|-?\.\d+")


@dataclass(frozen=True)
class Extraction:
    status: Literal["ok", "parse_failure"]
    answer: str | None  # canonical
    answer_raw: str | None
    reasoning: str  # response text with the final ANSWER line removed (think-blocks stripped)


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    return _UNCLOSED_THINK_RE.sub("", text).strip()


def _canonical_number(token: str) -> str | None:
    token = token.replace(",", "").replace(" ", "")
    try:
        if "/" in token:
            num, den = token.split("/")
            if int(den) == 0:
                return None
            frac = Fraction(Decimal(num)) / Fraction(int(den))
            if frac.denominator == 1:
                return str(frac.numerator)
            with localcontext() as ctx:
                ctx.prec = 12
                value = Decimal(frac.numerator) / Decimal(frac.denominator)
        else:
            value = Decimal(token)
    except Exception:
        return None
    with localcontext() as ctx:
        ctx.prec = 12
        value = +value
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def normalize_answer(raw: str) -> str | None:
    """Canonicalise an answer string. Returns ``None`` for empty answers."""
    cleaned = raw.strip().strip("*_`").strip()
    cleaned = re.sub(r"^\\boxed\{(.*)\}$", r"\1", cleaned)
    cleaned = cleaned.replace("$", "").replace("\\%", "").replace("%", "").strip()
    cleaned = cleaned.rstrip(".").strip()
    if not cleaned:
        return None
    numbers = _NUMBER_RE.findall(cleaned)
    if len(numbers) == 1:
        canonical = _canonical_number(numbers[0])
        if canonical is not None:
            return canonical
    return re.sub(r"\s+", " ", cleaned).lower()


def normalize_choice(raw: str) -> str | None:
    """Canonical (upper-case) option letter from an answer string, or ``None`` if not a letter.

    A lower-case letter is only accepted when it is the entire answer, so that prose such as
    "a good option" is never read as choice A.
    """
    cleaned = raw.strip().strip("*_`$").strip()
    cleaned = re.sub(r"^\\boxed\{(.*)\}$", r"\1", cleaned).strip().rstrip(".").strip()
    if not cleaned:
        return None
    m = _CHOICE_RE.match(cleaned)
    if m is None:
        return None
    letter = m.group("letter")
    if letter.islower() and len(cleaned.strip("()[]. ")) != 1:
        return None
    return letter.upper()


def extract_answer(text: str, answer_format: AnswerFormat = "numeric") -> Extraction:
    visible = strip_think(text)
    matches = list(_ANSWER_LINE_RE.finditer(visible))
    raw: str | None = None
    reasoning = visible
    if matches:
        last = matches[-1]
        raw = last.group("ans")
        reasoning = (visible[: last.start()] + visible[last.end() :]).strip()
    else:
        boxed = list(_BOXED_RE.finditer(visible))
        if boxed:
            raw = boxed[-1].group("ans")
    if raw is None:
        canonical = None
    elif answer_format == "choice":
        canonical = normalize_choice(raw)
    else:
        canonical = normalize_answer(raw)
    if canonical is None:
        return Extraction("parse_failure", None, raw, reasoning)
    return Extraction("ok", canonical, raw, reasoning)


def canonical_truth(
    ground_truth: str | None, answer_format: AnswerFormat = "numeric"
) -> str | None:
    """Canonical form of a ground-truth string, in the same space as extracted answers.

    Every comparison between model answers and ground truth (per-response correctness, plurality
    vote, erroneous consensus) must go through this function; canonicalising a multiple-choice
    letter with the numeric normaliser would lower-case it and silently mark every answer wrong.
    """
    if ground_truth is None:
        return None
    if answer_format == "choice":
        return normalize_choice(ground_truth)
    return normalize_answer(ground_truth)


def answers_match(
    candidate: str | None, ground_truth: str | None, answer_format: AnswerFormat = "numeric"
) -> bool | None:
    """Correctness of a canonical answer; ``None`` when it cannot be assessed."""
    truth = canonical_truth(ground_truth, answer_format)
    if candidate is None or truth is None:
        return None
    return candidate == truth
