# 02 — Ingestion and chunking

Ingestion turns local SciFact corpus rows into stable passage records that downstream indexes can consume. The inspection script is diagnostic; transformation is performed by the loader, validator, splitter, and storage helpers.

```mermaid
flowchart LR
    A[Raw SciFact Parquet] --> B[inspect_dataset.py<br/>inspect corpus, queries, qrels]
    A --> C[load_documents<br/>document_loader.py]
    C --> D[validate_documents<br/>filter IDs/text, deduplicate, normalize whitespace]
    D --> E[chunk_documents<br/>1,000 chars, 150 overlap]
    E --> F[save_chunks<br/>UTF-8 JSONL]
    F --> G[data/processed/chunks.jsonl]
```

## Steps and records

`src/ingestion/inspect_dataset.py` reads corpus and query Parquet plus qrels TSV, then prints sample rows, column names, counts, corpus word-count statistics, and the longest documents. It does not produce processed artifacts.

`src/ingestion/document_loader.py:load_documents()` reads `data/raw/corpus/corpus-00000-of-00001.parquet` via Pandas. Each row becomes a dictionary with `document_id`, `title`, `text`, and `metadata`, where metadata is `{"source": "scifact"}`. Values are converted to strings and stripped. `validate_documents(documents)` skips empty IDs/text and duplicate IDs and collapses whitespace runs in title and text. Null values converted with `str()` are a known robustness limitation.

`src/ingestion/chunker.py:chunk_documents(documents)` uses `RecursiveCharacterTextSplitter` with `chunk_size=1000`, `chunk_overlap=150`, and separators `['\n\n', '\n', '. ', ' ', '']`. The sizes are characters, not model tokens. The splitter prefers paragraph and line boundaries before finer splits.

For each source document, chunk indices begin at zero. A passage has this structure:

```python
{
    "chunk_id": "<document_id>_chunk_<index>",
    "document_id": "<parent id>",
    "title": "<title>",
    "text": "<passage>",
    "metadata": {"source": "scifact"}
}
```

Thus `chunk_id` identifies an indexed passage and `document_id` preserves the parent join key. `src/ingestion/storage.py:save_chunks(chunks)` creates the output directory and writes one UTF-8 JSON object per line to `data/processed/chunks.jsonl`; `load_chunks()` reads those lines back. `src/main.py:main()` executes loading, validation, splitting, persistence, and reload verification. The checked-in README records 5,183 documents and 10,302 chunks.

## Why it matters / decisions / interview focus

Passage retrieval can return focused evidence from long articles; parent IDs preserve provenance and permit document-level deduplication later. Recursive character splitting trades token-perfect sizing for readable boundary preference and simple local operation. Be ready to discuss overlap (boundary continuity versus index duplication), why metadata travels with chunks, and how you would harden null/schema validation without losing source identity.

Related: [embeddings](03-embeddings-and-vector-search.md), [ingestion diagram](diagrams/02-ingestion-flow.md).
