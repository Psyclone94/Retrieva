
import json
from pathlib import Path


OUTPUT_PATH = Path("data/processed/chunks.jsonl")


def save_chunks(chunks):

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Saved {len(chunks)} chunks to {OUTPUT_PATH}")


def load_chunks():

    chunks = []

    with OUTPUT_PATH.open("r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    return chunks
