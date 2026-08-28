from __future__ import annotations

from abc import ABC, abstractmethod

from vectorbench.models import Document


class VectorDBAdapter(ABC):
    """One uniform interface every backend must implement, so a new vector DB can be added
    without changing the runner, metrics, or report — keeping the comparison apples-to-apples."""

    name: str

    @abstractmethod
    def build_index(self, documents: list[Document]) -> None: ...

    @abstractmethod
    def query(self, vector: tuple[float, ...], k: int) -> list[str]:
        """Return up to k document ids, ranked most similar first."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "VectorDBAdapter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
