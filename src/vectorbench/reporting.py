from __future__ import annotations

import json
from dataclasses import asdict

from vectorbench.runner import BenchmarkResult

NOTE = (
    "VectorBench does not declare a single \"winner\" — read latency, recall, and resource "
    "usage together against your own use case. peak_rss_mb is a process-wide high-water mark: "
    "when multiple adapters run in the same process, later rows include earlier adapters' "
    "memory too. For an isolated resource reading, benchmark one adapter per CLI invocation."
)


def build_comparison_report(results: list[BenchmarkResult], output_format: str = "markdown") -> str:
    if output_format == "json":
        return json.dumps({"results": [asdict(result) for result in results], "note": NOTE}, indent=2)

    if output_format != "markdown":
        raise ValueError(f"Unknown report format '{output_format}'")

    if not results:
        return "# VectorBench comparison\n\n(no results)\n"

    lines = [
        "# VectorBench comparison",
        "",
        f"- Dataset: {results[0].dataset_name}",
        f"- k: {results[0].k}",
        f"- Documents: {results[0].num_documents}, Queries: {results[0].num_queries}",
        "",
        "| Adapter | Build (s) | p50 (ms) | p95 (ms) | Recall@k | Peak RSS (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        rss = f"{result.peak_rss_mb:.1f}" if result.peak_rss_mb is not None else "n/a"
        lines.append(
            f"| {result.adapter_name} | {result.index_build_seconds:.3f} | "
            f"{result.latency_p50_ms:.2f} | {result.latency_p95_ms:.2f} | "
            f"{result.mean_recall_at_k:.0%} | {rss} |"
        )
    lines.append("")
    lines.append(NOTE)
    return "\n".join(lines) + "\n"
