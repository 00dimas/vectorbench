from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

from vectorbench.adapters.base import VectorDBAdapter
from vectorbench.metrics import brute_force_top_k, percentile, recall_at_k
from vectorbench.models import Dataset
from vectorbench.resource import peak_rss_mb

AdapterFactory = Callable[[], VectorDBAdapter]


@dataclass(frozen=True)
class BenchmarkResult:
    adapter_name: str
    dataset_name: str
    k: int
    num_documents: int
    num_queries: int
    index_build_seconds: float
    latency_p50_ms: float
    latency_p95_ms: float
    mean_recall_at_k: float
    peak_rss_mb: Optional[float]


def run_benchmark(adapter_factory: AdapterFactory, dataset: Dataset, k: int = 10) -> BenchmarkResult:
    """Ground truth (brute-force exact search) is computed once per query against the same
    corpus every adapter indexes, so recall@k measures each adapter's approximate search
    quality against a fixed, reproducible reference — not against a hand-labeled dataset."""
    documents = list(dataset.documents)

    with adapter_factory() as adapter:
        start = time.perf_counter()
        adapter.build_index(documents)
        build_seconds = time.perf_counter() - start

        latencies_ms: list[float] = []
        recalls: list[float] = []
        for query in dataset.queries:
            ground_truth = brute_force_top_k(query.vector, documents, k)
            query_start = time.perf_counter()
            retrieved = adapter.query(query.vector, k)
            latencies_ms.append((time.perf_counter() - query_start) * 1000)
            recalls.append(recall_at_k(retrieved, ground_truth))

    return BenchmarkResult(
        adapter_name=adapter.name,
        dataset_name=dataset.name,
        k=k,
        num_documents=len(documents),
        num_queries=len(dataset.queries),
        index_build_seconds=build_seconds,
        latency_p50_ms=percentile(latencies_ms, 50),
        latency_p95_ms=percentile(latencies_ms, 95),
        mean_recall_at_k=sum(recalls) / len(recalls) if recalls else 0.0,
        peak_rss_mb=peak_rss_mb(),
    )
