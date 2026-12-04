# Retrieval flow

```mermaid
flowchart TD
    Q[Query] --> QE[Query embedding<br/>normalized 384D]
    QE --> VS[VectorSearch<br/>matrix dot product]
    C[Chunk JSONL] --> BM[BM25 tokenization and index]
    Q --> BM
    VS --> F[RRF fusion by chunk_id<br/>k = 60]
    BM --> F
    F --> D[Deduplicate parent document IDs]
    D --> OUT[Top-K unique documents with text and IDs]
    classDef dense fill:#e8f3ff,stroke:#3572a5
    classDef lexical fill:#eaf7ed,stroke:#39804a
    classDef fusion fill:#fff4dc,stroke:#a57920
    class QE,VS dense
    class C,BM lexical
    class F,D,OUT fusion
```

In the RAG path, `HybridRetriever.retrieve()` requests at least `candidate_k` candidates (default 20, bounded by chunk count) from each method before fusion. See [hybrid retrieval](../04-bm25-and-hybrid-retrieval.md).
