from vectorbench.metrics import brute_force_top_k, cosine_similarity, percentile, recall_at_k
from vectorbench.models import Document


def test_cosine_similarity_identical_vectors_is_one() -> None:
    assert abs(cosine_similarity((1.0, 0.0), (1.0, 0.0)) - 1.0) < 1e-9


def test_cosine_similarity_orthogonal_vectors_is_zero() -> None:
    assert abs(cosine_similarity((1.0, 0.0), (0.0, 1.0))) < 1e-9


def test_cosine_similarity_zero_vector_is_zero() -> None:
    assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0


def test_brute_force_top_k_ranks_by_similarity() -> None:
    documents = [
        Document("far", "far", (0.0, 1.0)),
        Document("close", "close", (0.99, 0.01)),
        Document("exact", "exact", (1.0, 0.0)),
    ]
    result = brute_force_top_k((1.0, 0.0), documents, k=2)
    assert result == ["exact", "close"]


def test_recall_at_k_full_overlap() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_recall_at_k_partial_overlap() -> None:
    assert recall_at_k(["a", "x", "y"], ["a", "b", "c"]) == 1 / 3


def test_recall_at_k_no_ground_truth_is_zero() -> None:
    assert recall_at_k(["a"], []) == 0.0


def test_percentile_p50_is_median() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0


def test_percentile_empty_is_zero() -> None:
    assert percentile([], 95) == 0.0
