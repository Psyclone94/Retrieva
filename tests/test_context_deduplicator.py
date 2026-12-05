
import pytest

from src.rag.context_deduplicator import deduplicate_context


@pytest.fixture
def chunks():
    return [
        {"chunk_id": "c1", "text": "Smoking causes lung cancer."},
        {"chunk_id": "c2", "text": "Smoking causes lung cancer."},
        {"chunk_id": "c3", "text": "Smoking is a major risk factor."},
        {"chunk_id": "c4", "text": "  Smoking causes lung cancer.  "},
        {"chunk_id": "c5", "text": ""},
    ]


def test_removes_exact_duplicates(chunks):
    result = deduplicate_context(chunks)

    assert len(result) == 2
    assert result[0]["chunk_id"] == "c1"
    assert result[1]["chunk_id"] == "c3"


def test_preserves_retrieval_order(chunks):
    result = deduplicate_context(chunks)

    assert [chunk["chunk_id"] for chunk in result] == ["c1", "c3"]


def test_empty_input():
    assert deduplicate_context([]) == []


def test_all_unique_chunks():
    chunks = [
        {"chunk_id": "c1", "text": "First passage."},
        {"chunk_id": "c2", "text": "Second passage."},
    ]

    result = deduplicate_context(chunks)

    assert len(result) == 2


def test_all_empty_chunks():
    chunks = [
        {"chunk_id": "c1", "text": ""},
        {"chunk_id": "c2", "text": "   "},
    ]

    assert deduplicate_context(chunks) == []
