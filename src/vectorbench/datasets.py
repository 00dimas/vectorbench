from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from vectorbench.errors import DatasetError
from vectorbench.models import Dataset, Document, QueryCase

EmbedFunction = Callable[[list[str]], list[tuple[float, ...]]]


def load_dataset(path: Path, embed: EmbedFunction) -> Dataset:
    """Load a {"name", "documents": [{"id","text"}], "queries": [{"id","text"}]} JSON file and
    embed every text once, up front, so every adapter indexes and queries the exact same
    vectors — the whole point of an apples-to-apples comparison."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON in {path}: {exc}") from exc

    documents_raw = payload.get("documents")
    queries_raw = payload.get("queries")
    if not documents_raw or not queries_raw:
        raise DatasetError(f"{path} must contain non-empty 'documents' and 'queries' arrays")

    document_vectors = embed([row["text"] for row in documents_raw])
    query_vectors = embed([row["text"] for row in queries_raw])

    documents = tuple(
        Document(doc_id=row["id"], text=row["text"], vector=vector)
        for row, vector in zip(documents_raw, document_vectors)
    )
    queries = tuple(
        QueryCase(query_id=row["id"], text=row["text"], vector=vector)
        for row, vector in zip(queries_raw, query_vectors)
    )
    return Dataset(name=payload.get("name", path.stem), documents=documents, queries=queries)
