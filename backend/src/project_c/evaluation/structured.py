"""Answer extraction for structured (JSON-schema) responses.

The counterpart of :func:`project_c.evaluation.answers.extract_answer` for responses produced
under ``inference.structured_output``: the provider constrains decoding to
``{"reasoning": str, "answer": str}`` and the answer is read from the ``answer`` field, then
canonicalised by the same normalisers as free-text answers (so metrics are comparable across
modes). There is deliberately no fallback to ``ANSWER:`` lines: a response that does not
satisfy the schema (e.g. truncated by ``max_tokens``) is a *parse failure*, never guessed at.
"""

from __future__ import annotations

import json
import re

from project_c.evaluation.answers import (
    AnswerFormat,
    Extraction,
    normalize_answer,
    normalize_choice,
    strip_think,
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def extract_structured(text: str, answer_format: AnswerFormat = "numeric") -> Extraction:
    visible = strip_think(text)
    body = _FENCE_RE.sub(r"\1", visible.strip())
    try:
        data = json.loads(body)
    except ValueError:
        return Extraction("parse_failure", None, None, visible)
    if not isinstance(data, dict) or "answer" not in data:
        return Extraction("parse_failure", None, None, visible)
    reasoning = data.get("reasoning")
    reasoning = reasoning.strip() if isinstance(reasoning, str) else ""
    raw = data["answer"]
    if isinstance(raw, bool) or not isinstance(raw, str | int | float):
        return Extraction("parse_failure", None, None, reasoning or visible)
    raw = str(raw)
    canonical = normalize_choice(raw) if answer_format == "choice" else normalize_answer(raw)
    if canonical is None:
        return Extraction("parse_failure", None, raw, reasoning)
    return Extraction("ok", canonical, raw, reasoning)
