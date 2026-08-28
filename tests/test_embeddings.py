from vectorbench.embeddings import hash_embed


def test_embedding_is_deterministic() -> None:
    assert hash_embed(["hello world"]) == hash_embed(["hello world"])


def test_different_text_yields_different_vector() -> None:
    a, b = hash_embed(["apples are sweet", "programming languages"])
    assert a != b


def test_vectors_are_unit_normalized() -> None:
    (vector,) = hash_embed(["some text with several distinct tokens"])
    norm_squared = sum(component * component for component in vector)
    assert abs(norm_squared - 1.0) < 1e-9


def test_respects_requested_dimensions() -> None:
    (vector,) = hash_embed(["text"], dimensions=16)
    assert len(vector) == 16
