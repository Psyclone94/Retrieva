
import pytest

from src.rag.context_order import order_context


@pytest.fixture
def chunks():
    return [
        {"chunk_id": "c1", "rrf_score": 0.015},
        {"chunk_id": "c2", "rrf_score": 0.032},
        {"chunk_id": "c3", "rrf_score": 0.021},
    ]


def test_relevance_order(chunks):
    result = order_context(chunks, strategy="relevance")

    assert [chunk["chunk_id"] for chunk in result] == [
        "c2", "c3", "c1"
    ]


def test_reverse_relevance_order(chunks):
    result = order_context(chunks, strategy="reverse_relevance")

    assert [chunk["chunk_id"] for chunk in result] == [
        "c1", "c3", "c2"
    ]


def test_empty_input():
    assert order_context([]) == []


def test_invalid_strategy(chunks):
    with pytest.raises(ValueError):
        order_context(chunks, strategy="random")
