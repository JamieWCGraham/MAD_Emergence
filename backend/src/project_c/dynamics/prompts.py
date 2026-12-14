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


def _require_version(version: str) -> None:
    if version != "v1":
        raise ValueError(f"unknown prompt template version: {version}")
