# Evaluation flow

```mermaid
flowchart LR
    Q[Queries Parquet] --> JOIN[Normalize IDs and keep judged queries]
    QR[Qrels TSV] --> JOIN
    JOIN --> EACH[Per-query retrieval]
    C[Chunks and parent document IDs] --> EACH
    E[Embedding matrix] --> EACH
    EACH --> R[Vector / BM25 / Hybrid ranked chunks]
    R --> DD[Keep highest-scoring chunk per parent]
    DD --> M[Recall@K, Precision@K, reciprocal rank@K]
    M --> AVG[Macro-average over judged queries]
    AVG --> OUT[Reported metrics]
    EACH --> F[Failure analysis per query]
    F --> CSV[retrieval_failure_analysis.csv]
    classDef dataset fill:#e8f3ff,stroke:#3572a5
    classDef method fill:#eaf7ed,stroke:#39804a
    classDef metric fill:#fff4dc,stroke:#a57920
    class Q,QR,C,E dataset
    class EACH,R,DD method
    class M,AVG,OUT,F,CSV metric
```

See [retrieval evaluation](../05-retrieval-evaluation.md) for qrels semantics, formulas, and the recorded results.
