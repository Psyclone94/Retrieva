
import pytest

from src.rag.prompt_builder import build_rag_prompt


def test_build_prompt():

    result = build_rag_prompt(
        query="What causes lung cancer?",
        context="[S1]\nTitle: Lung Cancer\nContent: Research findings."
    )

    assert "system_prompt" in result
    assert "user_prompt" in result


def test_query_in_user_prompt():

    result = build_rag_prompt(
        "What causes lung cancer?",
        "[S1] Research findings."
    )

    assert "What causes lung cancer?" in result["user_prompt"]


def test_context_in_user_prompt():

    context = "[S1] Research findings."

    result = build_rag_prompt(
        "Explain the findings.",
        context
    )

    assert context in result["user_prompt"]


def test_grounding_instruction():

    result = build_rag_prompt(
        "Explain the findings.",
        "[S1] Research findings."
    )

    assert "only information supported" in (
        result["system_prompt"]
    ).lower()


def test_empty_query():

    with pytest.raises(ValueError):
        build_rag_prompt("", "Some context")


def test_invalid_context():

    with pytest.raises(TypeError):
        build_rag_prompt("Some question", 123)
