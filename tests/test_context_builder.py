
import pytest

from src.rag.context_builder import assemble_context


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "chunk_id": "doc1_chunk_0",
            "document_id": "doc1",
            "title": "Lung Cancer Treatment",
            "text": "Research findings about lung cancer treatment."
        },
        {
            "chunk_id": "doc2_chunk_0",
            "document_id": "doc2",
            "title": "Cancer Immunotherapy",
            "text": "Research findings about immunotherapy."
        }
    ]


def test_context_assembly(retrieved_chunks):

    result = assemble_context(retrieved_chunks)

    assert "[S1]" in result["context"]
    assert "[S2]" in result["context"]
    assert len(result["sources"]) == 2
    assert result["token_count"] > 0


def test_source_metadata(retrieved_chunks):

    result = assemble_context(retrieved_chunks)

    assert result["sources"][0]["document_id"] == "doc1"
    assert result["sources"][0]["chunk_id"] == "doc1_chunk_0"


def test_context_token_budget(retrieved_chunks):

    result = assemble_context(
        retrieved_chunks,
        max_context_tokens=100
    )

    assert result["token_count"] <= 100


def test_empty_chunks():

    result = assemble_context([])

    assert result["context"] == ""
    assert result["sources"] == []
    assert result["token_count"] == 0


def test_invalid_context_token_budget():

    with pytest.raises(ValueError):
        assemble_context([], max_context_tokens=0)


def test_context_never_exceeds_token_budget(retrieved_chunks):

    max_context_tokens = 15

    result = assemble_context(
        retrieved_chunks,
        max_context_tokens=max_context_tokens
    )

    assert result["token_count"] <= max_context_tokens
