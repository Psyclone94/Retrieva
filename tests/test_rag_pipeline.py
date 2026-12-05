
from unittest.mock import Mock

import pytest

from src.rag.rag_pipeline import RAGPipeline


@pytest.fixture
def mock_retriever():

    retriever = Mock()

    retriever.retrieve.return_value = [
        {
            "chunk_id": "doc1_chunk_0",
            "document_id": "doc1",
            "title": "Lung Cancer Research",
            "text": "Research findings about lung cancer treatment.",
            "rrf_score": 0.03
        }
    ]

    return retriever


@pytest.fixture
def mock_llm():

    llm = Mock()
    llm.generate.return_value = (
        "Lung cancer treatment may include different therapies [S1]."
    )

    return llm


@pytest.fixture
def mock_relevance_checker():

    checker = Mock()
    checker.check.side_effect = lambda query, chunks: {
        "is_relevant": bool(chunks),
        "max_similarity": 0.8 if chunks else 0.0,
        "relevant_chunks": chunks,
    }

    return checker


def test_successful_rag_pipeline(
    mock_retriever,
    mock_llm,
    mock_relevance_checker
):

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm=mock_llm,
        relevance_checker=mock_relevance_checker
    )

    result = pipeline.ask("What are lung cancer treatments?")

    assert result["status"] == "success"
    assert result["answer"].endswith("[S1].")
    assert len(result["sources"]) == 1
    assert result["sources"][0]["document_id"] == "doc1"

    mock_retriever.retrieve.assert_called_once()
    mock_llm.generate.assert_called_once()


def test_empty_retrieval(
    mock_retriever,
    mock_llm,
    mock_relevance_checker
):

    mock_retriever.retrieve.return_value = []

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm=mock_llm,
        relevance_checker=mock_relevance_checker
    )

    result = pipeline.ask("What are lung cancer treatments?")

    assert result["status"] == "no_context"
    assert result["sources"] == []

    # LLM must not be called without context
    mock_llm.generate.assert_not_called()
    mock_relevance_checker.check.assert_not_called()


def test_invalid_query(mock_retriever, mock_llm, mock_relevance_checker):

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm=mock_llm,
        relevance_checker=mock_relevance_checker
    )

    with pytest.raises(ValueError):
        pipeline.ask("   ")

    mock_retriever.retrieve.assert_not_called()
    mock_llm.generate.assert_not_called()


def test_source_metadata_preserved(
    mock_retriever,
    mock_llm,
    mock_relevance_checker
):

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm=mock_llm,
        relevance_checker=mock_relevance_checker
    )

    result = pipeline.ask("Explain lung cancer.")

    source = result["sources"][0]

    assert source["source_id"] == "S1"
    assert source["title"] == "Lung Cancer Research"
    assert source["document_id"] == "doc1"
    assert source["chunk_id"] == "doc1_chunk_0"


def test_llm_receives_retrieved_context(
    mock_retriever,
    mock_llm,
    mock_relevance_checker
):

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm=mock_llm,
        relevance_checker=mock_relevance_checker
    )

    pipeline.ask("Explain lung cancer.")

    call_args = mock_llm.generate.call_args.kwargs

    assert "Lung Cancer Research" in call_args["user_prompt"]
    assert "Research findings about lung cancer treatment." in (
        call_args["user_prompt"]
    )
