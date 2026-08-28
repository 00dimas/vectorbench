from pathlib import Path

from vectorbench.adapters.qdrant import QdrantAdapter
from vectorbench.models import Document

DOCS = [
    Document("a", "a", (1.0, 0.0, 0.0)),
    Document("b", "b", (0.0, 1.0, 0.0)),
    Document("c", "c", (0.9, 0.1, 0.0)),
]


def test_build_index_and_query_returns_nearest_first(tmp_path: Path) -> None:
    with QdrantAdapter(tmp_path / "qdrant", dimensions=3) as adapter:
        adapter.build_index(DOCS)
        result = adapter.query((1.0, 0.0, 0.0), k=2)

    assert result[0] == "a"
    assert set(result) == {"a", "c"}


def test_query_limit_is_respected(tmp_path: Path) -> None:
    with QdrantAdapter(tmp_path / "qdrant", dimensions=3) as adapter:
        adapter.build_index(DOCS)
        result = adapter.query((1.0, 0.0, 0.0), k=1)

    assert len(result) == 1
