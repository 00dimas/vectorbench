from pathlib import Path

import pytest

from vectorbench.datasets import load_dataset
from vectorbench.embeddings import hash_embed
from vectorbench.errors import DatasetError

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_loads_bundled_sample_dataset() -> None:
    dataset = load_dataset(REPO_ROOT / "datasets" / "sample.json", embed=hash_embed)

    assert dataset.name == "sample-fruits-languages-animals"
    assert len(dataset.documents) >= 10
    assert len(dataset.queries) >= 3
    assert all(doc.vector for doc in dataset.documents)


def test_missing_documents_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"name": "bad", "queries": [{"id": "q1", "text": "x"}]}', encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path, embed=hash_embed)


def test_invalid_json_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path, embed=hash_embed)
