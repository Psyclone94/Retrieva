
import numpy as np
import pytest

from src.rag.relevance_checker import RelevanceChecker


class MockEmbeddingModel:

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    ):
        if isinstance(texts, str):
            if texts == "lung cancer":
                return np.array([1.0, 0.0])

        mapping = {
            "Relevant passage": [0.9, 0.1],
            "Irrelevant passage": [0.0, 1.0]
        }

        return np.array([mapping[text] for text in texts])


@pytest.fixture
def checker():
    return RelevanceChecker(
        embedding_model=MockEmbeddingModel(),
        threshold=0.8
    )


def test_relevant_chunk_is_selected(checker):
    chunks = [
        {"chunk_id": "c1", "text": "Relevant passage"},
        {"chunk_id": "c2", "text": "Irrelevant passage"}
    ]

    result = checker.check("lung cancer", chunks)

    assert result["is_relevant"] is True
    assert len(result["relevant_chunks"]) == 1
    assert result["relevant_chunks"][0]["chunk_id"] == "c1"


def test_irrelevant_chunks_are_rejected(checker):
    chunks = [
        {"chunk_id": "c2", "text": "Irrelevant passage"}
    ]

    result = checker.check("lung cancer", chunks)

    assert result["is_relevant"] is False
    assert result["relevant_chunks"] == []


def test_empty_chunks(checker):
    result = checker.check("lung cancer", [])

    assert result["is_relevant"] is False
    assert result["max_similarity"] == 0.0


def test_invalid_threshold():
    with pytest.raises(ValueError):
        RelevanceChecker(MockEmbeddingModel(), threshold=1.5)
