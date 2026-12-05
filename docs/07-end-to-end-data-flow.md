# 07 — End-to-end data flow

The offline preparation path creates chunk records and dense vectors; BM25 is built from chunks at runtime. The online query path uses both indexes, fuses results, builds bounded context, and asks Groq for a grounded answer. Evaluation is a separate offline path using judged queries and qrels.

```mermaid
flowchart TD
    subgraph prep[Offline preparation]
        A[SciFact corpus Parquet] --> B[Load, validate, normalize]
        B --> C[Recursive chunking]
        C --> D[chunks.jsonl]
        D --> E[Sentence Transformer embeddings]
        E --> F[embeddings.npy]
        D --> G[BM25Okapi index built at runtime]
    end
    subgraph serve[Query and generation]
        U[User query] --> Q[QueryProcessor]
        Q --> V[Vector search]
        Q --> B2[BM25 search]
        F --> V
        G --> B2
        V --> R[RRF fusion and parent dedup]
        B2 --> R
        R --> K[Top-K documents]
        K --> C2[ContextBuilder and source labels]
        C2 --> P[PromptBuilder]
        P --> L[Groq LLM]
        L --> O[Answer plus source metadata]
    end
    subgraph evaluation[Offline evaluation]
        X[Judged query Parquet rows] --> EV[Evaluate retrieval]
        Y[Qrels TSV] --> EV
        D --> EV
        F --> EV
        EV --> MET[Recall@K, Precision@K, MRR@K]
        MET --> FA[Failure analysis CSV]
    end
    classDef ingest fill:#e8f3ff,stroke:#3572a5,color:#142b40
    classDef retrieve fill:#eaf7ed,stroke:#39804a,color:#183622
    classDef evaluate fill:#fff4dc,stroke:#a57920,color:#47330b
    classDef generate fill:#f4eaff,stroke:#7445a5,color:#2e1944
    class A,B,C,D,E,F,G ingest
    class Q,V,B2,R,K retrieve
    class X,Y,EV,MET,FA evaluate
    class C2,P,L,O,U generate
```

The Python CLI entry points are `python -m src.main` for ingestion, `python -m src.search_runners.run_vector_search` for embedding/search setup, `python -m src.search_runners.run_hybrid_search` for a sample fused query, `python -m src.evaluation.evaluate_retrieval` for evaluation, and `python -m src.rag.run_rag` for interactive RAG. See root `README.md` for installation notes and caveats around declared dependencies.

## Why needed / decisions / interview focus

This view makes artifact boundaries and runtime work visible: embeddings persist, while the BM25 index is rebuilt from chunk text when `HybridRetriever` initializes. Be ready to explain reproducible artifact alignment, startup cost, evaluation isolation, and where an operational service/API would fit as future work.
