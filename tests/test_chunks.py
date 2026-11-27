
import json
from pathlib import Path


CHUNKS_PATH = Path("data/processed/chunks.jsonl")


def load_chunks():
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def test_total_chunks():
    chunks = load_chunks()
    assert len(chunks) == 10302


def test_unique_chunk_ids():
    chunks = load_chunks()

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_required_fields():
    chunks = load_chunks()

    required_fields = {
        "chunk_id",
        "document_id",
        "title",
        "text",
        "metadata"
    }

    for chunk in chunks:
        assert required_fields.issubset(chunk.keys())


def test_no_empty_chunk_text():
    chunks = load_chunks()

    for chunk in chunks:
        assert chunk["text"].strip() != ""
