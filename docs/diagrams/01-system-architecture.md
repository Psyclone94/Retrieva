# System architecture

```mermaid
flowchart TD
    subgraph data[Dataset and ingestion]
        RAW[SciFact corpus, queries, qrels] --> LOAD[Document loader and validation]
        LOAD --> CHUNK[Recursive chunker]
        CHUNK --> JSONL[chunks.jsonl]
    end
    subgraph indexes[Retrieval components]
        JSONL --> EMB[Sentence Transformer]
        EMB --> VEC[Normalized vectors in embeddings.npy]
        JSONL --> BM25[BM25Okapi built from chunks]
        VEC --> VS[VectorSearch]
        BM25 --> BS[BM25Search]
        VS --> RRF[RRF and parent deduplication]
        BS --> RRF
    end
    subgraph rag[RAG generation]
        USER[User] --> RP[QueryProcessor]
        RP --> RRF
        RRF --> CTX[ContextBuilder and source IDs]
        CTX --> PROMPT[PromptBuilder]
        PROMPT --> GROQ[GroqLLM]
        GROQ --> RESP[Answer and source metadata]
    end
    subgraph eval[Evaluation]
        QUERY[Judged queries] --> EVAL[Document-level evaluator]
        QRELS[Qrels] --> EVAL
        VEC --> EVAL
        BM25 --> EVAL
        EVAL --> METRICS[Recall@K, Precision@K, MRR@K]
        METRICS --> FAIL[Failure analysis]
    end
    classDef ingest fill:#e8f3ff,stroke:#3572a5,color:#142b40
    classDef retrieve fill:#eaf7ed,stroke:#39804a,color:#183622
    classDef evalstyle fill:#fff4dc,stroke:#a57920,color:#47330b
    classDef gen fill:#f4eaff,stroke:#7445a5,color:#2e1944
    class RAW,LOAD,CHUNK,JSONL,EMB,VEC ingest
    class BM25,VS,BS,RRF retrieve
    class QUERY,QRELS,EVAL,METRICS,FAIL evalstyle
    class USER,RP,CTX,PROMPT,GROQ,RESP gen
```

See [full data flow](../07-end-to-end-data-flow.md) and [RAG architecture](../06-rag-pipeline-architecture.md).
