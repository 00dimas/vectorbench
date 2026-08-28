from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class QueryCase:
    query_id: str
    text: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class Dataset:
    name: str
    documents: tuple[Document, ...]
    queries: tuple[QueryCase, ...]
