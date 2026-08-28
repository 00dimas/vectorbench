from __future__ import annotations

from vectorbench.adapters.base import VectorDBAdapter
from vectorbench.errors import AdapterError
from vectorbench.models import Document

TABLE_NAME = "vectorbench_items"


def _format_vector_literal(vector: tuple[float, ...]) -> str:
    return "[" + ",".join(repr(component) for component in vector) + "]"


class PgVectorAdapter(VectorDBAdapter):
    """pgvector over a real Postgres connection via psycopg (v3).

    Needs the `pgvector` extension enabled on the target database and the optional
    `vectorbench[pgvector]` dependency installed. Vector literals are passed as plain
    `'[...]'::vector` strings rather than requiring the separate `pgvector` Python package.
    The ivfflat index needs a reasonable number of rows to be effective — on tiny datasets
    Postgres may just sequential-scan, which is still correct, just not representative of
    large-scale behavior.
    """

    name = "pgvector"

    def __init__(self, dsn: str, dimensions: int, table: str = TABLE_NAME) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise AdapterError(
                "pgvector adapter requires the 'psycopg' package — install with "
                "`pip install vectorbench[pgvector]`"
            ) from exc

        self._table = table
        try:
            self._conn = psycopg.connect(dsn, autocommit=True)
        except psycopg.OperationalError as exc:
            raise AdapterError(f"Could not connect to Postgres: {exc}") from exc

        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"DROP TABLE IF EXISTS {table}")
            cur.execute(f"CREATE TABLE {table} (doc_id TEXT PRIMARY KEY, embedding vector({dimensions}))")

    def build_index(self, documents: list[Document]) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self._table} (doc_id, embedding) VALUES (%s, %s::vector)",
                [(doc.doc_id, _format_vector_literal(doc.vector)) for doc in documents],
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self._table}_embedding_idx "
                f"ON {self._table} USING ivfflat (embedding vector_cosine_ops)"
            )

    def query(self, vector: tuple[float, ...], k: int) -> list[str]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT doc_id FROM {self._table} ORDER BY embedding <=> %s::vector LIMIT %s",
                (_format_vector_literal(vector), k),
            )
            return [row[0] for row in cur.fetchall()]

    def close(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self._table}")
        self._conn.close()
