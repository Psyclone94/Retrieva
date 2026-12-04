
from unittest.mock import Mock

import pytest

import src.rag.retriever as retriever_module


def test_hybrid_retriever(monkeypatch):

    chunks = [
        {
            "chunk_id": "doc1_chunk_0",
            "document_id": "doc1",
            "title": "Cancer Research",
            "text": "Cancer treatment research"
        }
    ]

    embeddings = [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(
        retriever_module,
        "load_chunks",
        lambda: chunks
    )

    monkeypatch.setattr(
        retriever_module,
        "load_embeddings",
        lambda: embeddings
    )

    fake_model = Mock()
    fake_model.encode.return_value = [0.1, 0.2, 0.3]

    monkeypatch.setattr(
        retriever_module,
        "load_embedding_model",
        lambda: fake_model
    )

    monkeypatch.setattr(
        retriever_module,
        "build_bm25_index",
        lambda chunks: "fake_index"
    )

    monkeypatch.setattr(
        retriever_module,
        "top_k_search",
        lambda **kwargs: [
            {
                **chunks[0],
                "score": 0.9
            }
        ]
    )

    monkeypatch.setattr(
        retriever_module,
        "bm25_search",
        lambda **kwargs: [
            {
                **chunks[0],
                "score": 2.0
            }
        ]
    )

    monkeypatch.setattr(
        retriever_module,
        "reciprocal_rank_fusion",
        lambda *args, **kwargs: [
            {
                **chunks[0],
                "rrf_score": 0.032
            }
        ]
    )

    retriever = retriever_module.HybridRetriever()

    results = retriever.retrieve(
        "What causes cancer?",
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "doc1"
    assert "rrf_score" in results[0]


def test_invalid_top_k():

    # No real model or data loading needed for this validation.
    with pytest.raises(ValueError):
        retriever_module.HybridRetriever.retrieve(
            object.__new__(retriever_module.HybridRetriever),
            "test query",
            top_k=0
        )
