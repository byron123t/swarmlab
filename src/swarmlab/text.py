from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[a-z][a-z0-9'-]*")

# Deliberately small and inspectable. Sentiment is a feature, not a truth label.
POSITIVE_WORDS = {
    "benefit",
    "better",
    "clear",
    "effective",
    "fair",
    "good",
    "help",
    "hope",
    "improve",
    "opportunity",
    "positive",
    "safe",
    "support",
    "trust",
    "win",
}
NEGATIVE_WORDS = {
    "angry",
    "bad",
    "confusing",
    "cost",
    "danger",
    "fail",
    "fear",
    "harm",
    "loss",
    "negative",
    "risk",
    "scam",
    "threat",
    "unfair",
    "worse",
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def sentiment(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    positive = sum(token in POSITIVE_WORDS for token in tokens)
    negative = sum(token in NEGATIVE_WORDS for token in tokens)
    scored = positive + negative
    if not scored:
        return 0.0
    return (positive - negative) / scored


def hashed_embedding(text: str, dimensions: int = 64) -> tuple[float, ...]:
    """Return a local, deterministic feature-hash embedding with no model calls."""

    vector = [0.0] * dimensions
    tokens = tokenize(text)
    features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude:
        vector = [value / magnitude for value in vector]
    return tuple(vector)


def merge_embeddings(parts: Iterable[tuple[float, ...]]) -> tuple[float, ...]:
    parts = list(parts)
    if not parts:
        return hashed_embedding("")
    vector = [sum(values) for values in zip(*parts)]
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude:
        vector = [value / magnitude for value in vector]
    return tuple(vector)


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right))

