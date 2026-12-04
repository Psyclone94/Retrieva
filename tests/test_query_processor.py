import pytest

from src.rag.query_processor import process_query


def test_valid_query():
    assert process_query("What causes lung cancer?") == (
        "What causes lung cancer?"
    )


def test_normalize_whitespace():
    assert process_query("  What   causes   lung cancer?  ") == (
        "What causes lung cancer?"
    )


def test_empty_query():
    with pytest.raises(ValueError):
        process_query("   ")


def test_invalid_query_type():
    with pytest.raises(TypeError):
        process_query(123)