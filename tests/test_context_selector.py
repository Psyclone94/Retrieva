
import pytest

from src.rag.context_selector import select_context


@pytest.fixture
def retrieved_chunks():
    return [
        {"chunk_id": "c1", "rrf_score": 0.032},
        {"chunk_id": "c2", "rrf_score": 0.029},
        {"chunk_id": "c3", "rrf_score": 0.018},
        {"chunk_id": "c4", "rrf_score": 0.009},
    ]


def test_score_filtering(retrieved_chunks):

    result = select_context(
        retrieved_chunks,
        min_rrf_score=0.015
    )

    assert len(result) == 3
    assert result[-1]["chunk_id"] == "c3"


def test_max_chunks(retrieved_chunks):

    result = select_context(
        retrieved_chunks,
        min_rrf_score=0.0,
        max_chunks=2
    )

    assert len(result) == 2


def test_empty_results():

    result = select_context([])

    assert result == []


def test_invalid_threshold(retrieved_chunks):

    with pytest.raises(ValueError):
        select_context(
            retrieved_chunks,
            min_rrf_score=-0.1
        )


def test_invalid_max_chunks(retrieved_chunks):

    with pytest.raises(ValueError):
        select_context(
            retrieved_chunks,
            max_chunks=0
        )


def test_missing_rrf_score():

    with pytest.raises(ValueError):
        select_context([{"chunk_id": "c1"}])
