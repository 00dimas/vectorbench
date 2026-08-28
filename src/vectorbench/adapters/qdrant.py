from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from vectorbench.adapters.base import VectorDBAdapter
from vectorbench.models import Document

COLLECTION_NAME = "vectorbench"


class QdrantAdapter(VectorDBAdapter):
    """Embedded Qdrant (local on-disk mode) — no server to run.

    Qdrant point ids must be an unsigned int or UUID, not an arbitrary string, so this adapter
    keeps its own index -> doc_id map rather than using doc_id as the point id directly.
    """

    name = "qdrant"

    def __init__(self, path: Path, dimensions: int) -> None:
        self._client = QdrantClient(path=str(path))
        if self._client.collection_exists(COLLECTION_NAME):
            self._client.delete_collection(COLLECTION_NAME)
        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dimensions, distance=Distance.COSINE),
        )
        self._id_to_doc_id: dict[int, str] = {}

    def build_index(self, documents: list[Document]) -> None:
        points = []
        for index, doc in enumerate(documents):
            self._id_to_doc_id[index] = doc.doc_id
            points.append(PointStruct(id=index, vector=list(doc.vector)))
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    def query(self, vector: tuple[float, ...], k: int) -> list[str]:
        response = self._client.query_points(collection_name=COLLECTION_NAME, query=list(vector), limit=k)
        return [self._id_to_doc_id[point.id] for point in response.points]

    def close(self) -> None:
        self._client.close()
