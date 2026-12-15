"""Deterministic mock inference backend (no models required).

The mock simulates a noisy reasoner/peer-influenced agent so the whole pipeline can be
tested and demonstrated offline:

* It never sees ground truth. It can only "solve" a question that contains an arithmetic
  expression in backticks (e.g. ``Compute `17*3+4`.``); other questions receive
  pseudo-random answers.
* Initial answers are correct with probability ``1 - error_rate[model]``.
* Revised answers may adopt the modal peer answer (conformity), may self-correct, or keep
  the agent's previous answer.
* All behaviour is a pure function of (model, request seed, prompt), so runs are exactly
  reproducible.
"""

from __future__ import annotations

import ast
import asyncio
import json
import operator
import os
import re
from collections import Counter
from fractions import Fraction
from typing import Any

from project_c.inference.base import InferenceProvider, InferenceRequest, InferenceResponse
from project_c.utils.seeding import derive_rng

_ANSWER_RE = re.compile(r"ANSWER:\s*(\S+)")
_EXPR_RE = re.compile(r"`([^`]+)`")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _eval_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return Fraction(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    raise ValueError("unsupported expression")


def safe_eval(expr: str) -> Fraction | None:
    try:
        return _eval_node(ast.parse(expr.strip(), mode="eval").body)
    except Exception:
        return None


def _fmt(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.6g}"


class MockProvider(InferenceProvider):
    name = "mock"
    supports_seed = True
    supports_logprobs = False

    def __init__(
        self,
        error_rates: dict[str, float] | None = None,
        default_error_rate: float = 0.3,
        conformity: float = 0.5,
        self_correction: float = 0.15,
        latency_s: float | None = None,
    ) -> None:
        # Optional simulated latency (PROJECT_C_MOCK_LATENCY_S) to demo live progress in the UI.
        self.latency_s = (
            latency_s
            if latency_s is not None
            else float(os.environ.get("PROJECT_C_MOCK_LATENCY_S", 0))
        )
        self.error_rates = error_rates or {"mock-a": 0.25, "mock-b": 0.45}
        self.default_error_rate = default_error_rate
        self.conformity = conformity
        self.self_correction = self_correction

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        user = request.messages[-1]["content"]
        rng = derive_rng("mock", request.model, request.seed, user)
        err = self.error_rates.get(request.model, self.default_error_rate)

        question = user.split("Question:\n", 1)[-1].split("\n\n", 1)[0]
        expr = _EXPR_RE.search(question)
        truth = safe_eval(expr.group(1)) if expr else None
        correct = _fmt(truth) if truth is not None else None

        def wrong() -> str:
            if truth is not None:
                return _fmt(truth + rng.choice([-10, -2, -1, 1, 2, 10]))
            return str(rng.randint(0, 99))

        own_section = user.split("Your previous response:\n", 1)
        if len(own_section) == 1:
            answer = correct if (correct is not None and rng.random() > err) else wrong()
            note = "initial independent attempt"
        else:
            body = own_section[1]
            own_text, _, peer_text = body.partition("Responses from peers")
            own_found = _ANSWER_RE.findall(own_text)
            own = own_found[-1] if own_found else wrong()
            peers = _ANSWER_RE.findall(peer_text)
            answer, note = own, "kept previous answer"
            if peers:
                modal, count = Counter(peers).most_common(1)[0]
                if modal != own and rng.random() < self.conformity * count / len(peers):
                    answer, note = modal, "adopted the modal peer answer"
            if answer == own and correct is not None and own != correct:
                if rng.random() < self.self_correction * (1 - err):
                    answer, note = correct, "self-corrected"

        if request.response_schema is not None:  # structured mode: schema-shaped JSON
            text = json.dumps({"reasoning": f"[mock:{request.model}] {note}.", "answer": answer})
        else:
            text = f"[mock:{request.model}] {note}.\nANSWER: {answer}"
        in_tokens = sum(len(m["content"].split()) for m in request.messages)
        meta: dict[str, Any] = {"mock": True}
        return InferenceResponse(
            text=text,
            model=request.model,
            provider=self.name,
            input_tokens=in_tokens,
            output_tokens=len(text.split()),
            latency_s=0.0,
            stop_reason="stop",
            raw_metadata=meta,
            unsupported=[
                *(["logprobs"] if request.logprobs else []),
                *(["context_length"] if request.context_length is not None else []),
            ],
        )

    async def health(self, models: list[str] | None = None) -> dict[str, Any]:
        return {
            "provider": self.name,
            "available": True,
            "models": sorted(self.error_rates),
            "generation_ok": True,
            "detail": "deterministic mock backend",
        }
