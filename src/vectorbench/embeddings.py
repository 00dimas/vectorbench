from __future__ import annotations

import hashlib
import math
import re

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def hash_embed(texts: list[str], dimensions: int = 64) -> list[tuple[float, ...]]:
    """Deterministic, offline, download-free embedding.

    VectorBench measures how vector DBs index and query a FIXED set of vectors — the choice of
    embedding model is orthogonal to that and would just add non-determinism and a network
    dependency. Every adapter gets byte-identical vectors for the same text, every run.
    """
    vectors = []
    for text in texts:
        vector = [0.0] * dimensions
        for token in _TOKEN_PATTERN.findall(text.casefold()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % dimensions] += -1.0 if value & 1 else 1.0
        norm = math.sqrt(sum(component * component for component in vector)) or 1.0
        vectors.append(tuple(component / norm for component in vector))
    return vectors
