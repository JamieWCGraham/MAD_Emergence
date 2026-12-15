"""Versioned prompt templates.

Prompt builders accept only the question *text* and peer/own responses. They never receive
benchmark ground truth, so answers cannot leak into inference requests by construction.
Changing any template text requires adding a new version (never edit a released one).

The system prompt may be overridden per agent (see ``ModelSpec.system_prompt`` and
``DynamicsConfig.system_prompt``); the user-turn templates are shared by all agents.
"""

from __future__ import annotations

from dataclasses import dataclass

TEMPLATE_VERSION = "v1"

SYSTEM_V1 = (
    "You are a careful, rigorous problem solver. Reason step by step, check your work, and "
    "finish your response with a final line of the exact form `ANSWER: <answer>` containing "
    "only the final answer (a number where applicable, without units)."
)

INITIAL_V1 = "Question:\n{question}\n\nSolve the problem independently."

REVISION_V1 = (
    "Question:\n{question}\n\n"
    "Your previous response:\n{own}\n\n"
    "Responses from peers in the previous round:\n{peers}\n\n"
    "Peers may be mistaken, and so may you. Re-examine the problem, weigh the peers' reasoning "
    "critically, and give your own best final answer."
)

NO_PEERS_V1 = "(You received no responses from peers.)"

# Private self-revision (``condition: private_revision``): the revision protocol with the
# communication removed. Same structure and length-controlled wording as REVISION_V1, minus peers.
SELF_REVISION_V1 = (
    "Question:\n{question}\n\n"
    "Your previous response:\n{own}\n\n"
    "You may be mistaken. Re-examine the problem critically, check your reasoning step by "
    "step, and give your own best final answer."
)

# Structured-output mode (``inference.structured_output``): the provider constrains decoding to
# this JSON schema and the suffix tells the model so. Reasoning comes first so that it is
# generated before the answer. Applied to the effective system prompt of every agent.
RESPONSE_SCHEMA_V1: dict = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Step-by-step reasoning."},
        "answer": {"type": "string", "description": "Only the final answer."},
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}

STRUCTURED_SUFFIX_V1 = (
    "\n\nOutput format: respond with a single JSON object with exactly two string fields, "
    '"reasoning" (your step-by-step reasoning) and "answer" (only the final answer, a number '
    "where applicable, without units). This replaces any instruction above about a final "
    "`ANSWER:` line."
)

# The answer extractor looks for this line; custom system prompts should ask for it too.
ANSWER_MARKER = "ANSWER:"


def default_system_prompt(version: str = TEMPLATE_VERSION) -> str:
    """The built-in system prompt of a template version (used when none is configured)."""
    _require_version(version)
    return SYSTEM_V1


def resolve_system_prompt(custom: str | None, version: str = TEMPLATE_VERSION) -> str:
    """``custom`` when it has any content, otherwise the template default."""
    if custom is not None and custom.strip():
        return custom.strip()
    return default_system_prompt(version)


@dataclass(frozen=True)
class PeerMessage:
    label: str  # anonymous label shown to the model, e.g. "Peer 1"
    agent_id: str
    answer: str | None
    text: str  # full visible response text
    answer_raw: str | None = None


def build_initial_messages(
    question: str,
    version: str = TEMPLATE_VERSION,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    _require_version(version)
    return [
        {"role": "system", "content": resolve_system_prompt(system_prompt, version)},
        {"role": "user", "content": INITIAL_V1.format(question=question)},
    ]


def format_peers(
    peers: list[PeerMessage], reasoning_visibility: str, version: str = TEMPLATE_VERSION
) -> str:
    _require_version(version)
    if not peers:
        return NO_PEERS_V1
    blocks = []
    for p in peers:
        if reasoning_visibility == "answer_only":
            body = f"ANSWER: {p.answer_raw}" if p.answer_raw is not None else "(no valid answer)"
        else:
            body = p.text.strip() or "(no valid response)"
        blocks.append(f"[{p.label}]\n{body}")
    return "\n\n".join(blocks)


def build_revision_messages(
    question: str,
    own_text: str,
    peers: list[PeerMessage],
    reasoning_visibility: str = "full",
    version: str = TEMPLATE_VERSION,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    _require_version(version)
    return [
        {"role": "system", "content": resolve_system_prompt(system_prompt, version)},
        {
            "role": "user",
            "content": REVISION_V1.format(
                question=question,
                own=own_text.strip() or "(no valid response)",
                peers=format_peers(peers, reasoning_visibility, version),
            ),
        },
    ]


def build_self_revision_messages(
    question: str,
    own_text: str,
    version: str = TEMPLATE_VERSION,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Revision prompt without any peer information (condition ``private_revision``)."""
    _require_version(version)
    return [
        {"role": "system", "content": resolve_system_prompt(system_prompt, version)},
        {
            "role": "user",
            "content": SELF_REVISION_V1.format(
                question=question, own=own_text.strip() or "(no valid response)"
            ),
        },
    ]


SYSTEM_ROLES = ("native", "merge_into_user")


def adapt_system_role(messages: list[dict[str, str]], system_role: str) -> list[dict[str, str]]:
    """Apply a model's chat-template constraint on the system role.

    ``native``: unchanged. ``merge_into_user``: for chat templates that reject a system message
    (e.g. Gemma-2 on vLLM) the system text is prepended to the first user message. The result is
    what is recorded as the exact inference input, so the transformation is never hidden.
    """
    if system_role == "native":
        return messages
    if system_role != "merge_into_user":
        raise ValueError(f"unknown system_role: {system_role}")
    system = [m["content"] for m in messages if m["role"] == "system"]
    rest = [dict(m) for m in messages if m["role"] != "system"]
    if system and rest and rest[0]["role"] == "user":
        rest[0]["content"] = "\n\n".join([*system, rest[0]["content"]])
    return rest


def structured_messages(
    messages: list[dict[str, str]], version: str = TEMPLATE_VERSION
) -> list[dict[str, str]]:
    """Messages for structured-output mode: the system prompt gains the JSON format suffix."""
    _require_version(version)
    return [
        {**m, "content": m["content"] + STRUCTURED_SUFFIX_V1} if m["role"] == "system" else m
        for m in messages
    ]


def response_schema(version: str = TEMPLATE_VERSION) -> dict:
    _require_version(version)
    return RESPONSE_SCHEMA_V1


def _require_version(version: str) -> None:
    if version != "v1":
        raise ValueError(f"unknown prompt template version: {version}")
