from __future__ import annotations

from pathlib import Path

import chromadb

from vectorbench.adapters.base import VectorDBAdapter
from vectorbench.models import Document

COLLECTION_NAME = "vectorbench"


class ChromaAdapter(VectorDBAdapter):
    """Embedded Chroma — no server to run. Vectors are supplied directly (`embeddings=`), so
    Chroma never re-embeds text itself; every adapter in a run shares identical vectors."""

    name = "chroma"

    def __init__(self, path: Path) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    def build_index(self, documents: list[Document]) -> None:
        self._collection.add(
            ids=[doc.doc_id for doc in documents],
            embeddings=[list(doc.vector) for doc in documents],
        )

    def query(self, vector: tuple[float, ...], k: int) -> list[str]:
        result = self._collection.query(query_embeddings=[list(vector)], n_results=k)
        return list(result["ids"][0])

    def close(self) -> None:
        pass  # PersistentClient has no explicit close; the caller owns the storage directory.
