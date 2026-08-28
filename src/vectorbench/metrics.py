from __future__ import annotations

import math

from vectorbench.models import Document


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def brute_force_top_k(query_vector: tuple[float, ...], documents: list[Document], k: int) -> list[str]:
    """Exact nearest neighbors by full scan — the ground truth every adapter's approximate
    search is measured against, exactly as ann-benchmarks-style recall@k is defined."""
    ranked = sorted(documents, key=lambda doc: cosine_similarity(query_vector, doc.vector), reverse=True)
    return [doc.doc_id for doc in ranked[:k]]


def recall_at_k(retrieved_ids: list[str], ground_truth_ids: list[str]) -> float:
    if not ground_truth_ids:
        return 0.0
    truth = set(ground_truth_ids)
    hits = sum(1 for doc_id in retrieved_ids if doc_id in truth)
    return hits / len(truth)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[index]
