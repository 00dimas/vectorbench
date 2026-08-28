import os
from pathlib import Path

import pytest

from vectorbench.models import Document

try:
    import psycopg  # noqa: F401

    HAS_PSYCOPG = True
except ImportError:
    HAS_PSYCOPG = False

PG_DSN = os.getenv("VECTORBENCH_PG_DSN")

pytestmark = pytest.mark.skipif(
    not (HAS_PSYCOPG and PG_DSN),
    reason="requires the optional 'psycopg' dependency and a live Postgres+pgvector via VECTORBENCH_PG_DSN",
)

DOCS = [
    Document("a", "a", (1.0, 0.0, 0.0)),
    Document("b", "b", (0.0, 1.0, 0.0)),
    Document("c", "c", (0.9, 0.1, 0.0)),
]


def test_build_index_and_query_returns_nearest_first(tmp_path: Path) -> None:
    from vectorbench.adapters.pgvector import PgVectorAdapter

    with PgVectorAdapter(PG_DSN, dimensions=3, table="vectorbench_test_items") as adapter:
        adapter.build_index(DOCS)
        result = adapter.query((1.0, 0.0, 0.0), k=2)

    assert result[0] == "a"
    assert set(result) == {"a", "c"}
