import pytest

from src.evaluation.metrics import reciprocal_rank_at_k, deduplicate_documents, recall_at_k


def test_recall_at_k():

    retrieved = ["D1", "D2", "D3", "D4", "D5"]
    relevant = {"D1", "D3", "D6", "D7"}

    result = recall_at_k(retrieved, relevant, k=5)

    assert result == pytest.approx(0.5)


def test_no_relevant_documents():

    retrieved = ["D1", "D2"]
    relevant = set()

    result = recall_at_k(retrieved, relevant, k=5)

    assert result == 0.0


def test_deduplicate_documents():
    results = [
        {"chunk_id": "C1", "document_id": "D1", "score": 0.95},
        {"chunk_id": "C2", "document_id": "D1", "score": 0.91},
        {"chunk_id": "C3", "document_id": "D2", "score": 0.89},
        {"chunk_id": "C4", "document_id": "D3", "score": 0.85},
        {"chunk_id": "C5", "document_id": "D2", "score": 0.82},
    ]

    output = deduplicate_documents(results)

    assert len(output) == 3
    assert [r["document_id"] for r in output] == ["D1", "D2", "D3"]
    assert [r["chunk_id"] for r in output] == ["C1", "C3", "C4"]


def test_deduplicate_documents_with_rrf_score():
    results = [
        {"chunk_id": "C1", "document_id": "D1", "rrf_score": 0.03},
        {"chunk_id": "C2", "document_id": "D1", "rrf_score": 0.02},
        {"chunk_id": "C3", "document_id": "D2", "rrf_score": 0.025},
    ]

    output = deduplicate_documents(results, score_key="rrf_score")

    assert len(output) == 2
    assert output[0]["document_id"] == "D1"
    assert output[1]["document_id"] == "D2"


def test_deduplicate_empty_results():
    assert deduplicate_documents([]) == []

from src.evaluation.metrics import precision_at_k


def test_precision_at_k():
    retrieved = ["D1", "D2", "D3", "D4", "D5"]
    relevant = {"D1", "D3", "D6", "D7"}

    result = precision_at_k(retrieved, relevant, k=5)

    assert result == 0.4


def test_precision_no_relevant_documents():
    retrieved = ["D1", "D2", "D3"]
    relevant = set()

    assert precision_at_k(retrieved, relevant, k=3) == 0.0


def test_precision_with_fewer_than_k_results():
    retrieved = ["D1", "D2"]
    relevant = {"D1", "D2", "D3"}

    assert precision_at_k(retrieved, relevant, k=5) == 0.4


def test_precision_invalid_k():
    import pytest

    with pytest.raises(ValueError):
        precision_at_k(["D1"], {"D1"}, k=0)



def test_reciprocal_rank_first_position():
    retrieved = ["D1", "D2", "D3"]
    relevant = {"D1"}

    assert reciprocal_rank_at_k(retrieved, relevant, 5) == 1.0


def test_reciprocal_rank_third_position():
    retrieved = ["D1", "D2", "D3"]
    relevant = {"D3"}

    assert reciprocal_rank_at_k(retrieved, relevant, 5) == 1 / 3


def test_reciprocal_rank_no_relevant_document():
    retrieved = ["D1", "D2", "D3"]
    relevant = {"D5"}

    assert reciprocal_rank_at_k(retrieved, relevant, 5) == 0.0


def test_reciprocal_rank_outside_k():
    retrieved = ["D1", "D2", "D3"]
    relevant = {"D3"}

    assert reciprocal_rank_at_k(retrieved, relevant, 2) == 0.0