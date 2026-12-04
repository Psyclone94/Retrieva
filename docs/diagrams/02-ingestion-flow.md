# Ingestion flow

```mermaid
flowchart LR
    C[Corpus Parquet] --> I[inspect_dataset.py<br/>diagnostics]
    Q[Queries Parquet] --> I
    R[Qrels TSV] --> I
    C --> L[load_documents]
    L --> V[validate_documents<br/>filter and whitespace normalization]
    V --> S[chunk_documents<br/>1000 character size / 150 overlap]
    S --> ID[chunk_id + parent document_id<br/>title, text, metadata]
    ID --> W[save_chunks]
    W --> J[data/processed/chunks.jsonl]
    J --> RL[load_chunks]
```

Source details: [ingestion and chunking](../02-ingestion-and-chunking.md).
