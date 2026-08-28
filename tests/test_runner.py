from pathlib import Path

from vectorbench.adapters.chroma import ChromaAdapter
from vectorbench.models import Dataset, Document, QueryCase
from vectorbench.runner import run_benchmark

DOCUMENTS = (
    Document("a", "a", (1.0, 0.0, 0.0)),
    Document("b", "b", (0.0, 1.0, 0.0)),
    Document("c", "c", (0.9, 0.1, 0.0)),
)
QUERIES = (QueryCase("q1", "near a", (1.0, 0.0, 0.0)),)


def test_run_benchmark_reports_perfect_recall_for_exact_search(tmp_path: Path) -> None:
    dataset = Dataset(name="tiny", documents=DOCUMENTS, queries=QUERIES)

    result = run_benchmark(lambda: ChromaAdapter(tmp_path / "chroma"), dataset, k=2)

    assert result.adapter_name == "chroma"
    assert result.dataset_name == "tiny"
    assert result.num_documents == 3
    assert result.num_queries == 1
    assert result.mean_recall_at_k == 1.0
    assert result.index_build_seconds >= 0.0
    assert result.latency_p50_ms >= 0.0
