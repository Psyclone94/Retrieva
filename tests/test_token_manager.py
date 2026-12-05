
import pytest

from src.rag.token_manager import TokenManager


@pytest.fixture
def token_manager():
    return TokenManager()


def test_count_tokens(token_manager):
    result = token_manager.count_tokens("Hello world")

    assert result > 0


def test_empty_text(token_manager):
    assert token_manager.count_tokens("") == 0


def test_fits_budget(token_manager):
    assert token_manager.fits_budget("Hello world", max_tokens=10)


def test_exceeds_budget(token_manager):
    text = "Hello world " * 100

    assert not token_manager.fits_budget(text, max_tokens=10)


def test_invalid_budget(token_manager):
    with pytest.raises(ValueError):
        token_manager.fits_budget("Hello", max_tokens=0)
