"""Deterministic seed derivation.

All randomness in an experiment is derived from the single master seed in the
configuration by hashing a tuple of labels, so every random decision (peer
order, tie-breaking, graph generation, request seeds) is reproducible and
independent of execution order or concurrency.
"""

from __future__ import annotations

import hashlib
import random


def derive_seed(*parts: object, bits: int = 31) -> int:
    digest = hashlib.sha256("\x1f".join(repr(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**bits)


def derive_rng(*parts: object) -> random.Random:
    return random.Random(derive_seed(*parts, bits=63))
