
import pytest

from src.retrieval.vector_search import cosine_similarity


def test_identical_direction():
    vector_a = [1, 2]
    vector_b = [2, 4]

    score = cosine_similarity(vector_a, vector_b)

    assert score == pytest.approx(1.0)


def test_perpendicular_vectors():
    vector_a = [1, 0]
    vector_b = [0, 1]

    score = cosine_similarity(vector_a, vector_b)

    assert score == pytest.approx(0.0)


def test_opposite_vectors():
    vector_a = [1, 0]
    vector_b = [-1, 0]

    score = cosine_similarity(vector_a, vector_b)

    assert score == pytest.approx(-1.0)


def test_zero_vector():
    vector_a = [0, 0]
    vector_b = [1, 2]

    with pytest.raises(ValueError):
        cosine_similarity(vector_a, vector_b)
