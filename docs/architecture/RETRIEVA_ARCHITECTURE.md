# RETRIEVA Architecture

This document maps the checked-in implementation. It distinguishes offline artifact preparation, runtime retrieval, retrieval evaluation, and RAG answer generation. Paths below are repository-relative.

## System architecture

```mermaid
flowchart TD
  subgraph prep[Offline data preparation]
    CORPUS[SciFact corpus Parquet] --> LOAD[load_documents]
    LOAD --> VALIDATE[validate_documents]
    VALIDATE --> CHUNK[chunk_documents<br/>1000 chars / 150 overlap]
    CHUNK --> JSONL[chunks.jsonl]
    JSONL --> ENCODE[SentenceTransformer<br/>all-MiniLM-L6-v2]
    ENCODE --> EMB[embeddings.npy<br/>normalized 384D vectors]
  end
  subgraph online[Interactive RAG request]
    U[User query] --> RP[RAGPipeline.ask]
    RP --> QP[process_query]
    QP --> HR[HybridRetriever.retrieve]
    EMB --> VS[Vector search<br/>dot product]
    JSONL --> BI[Build BM25Okapi index]
    HR --> VS
    HR --> BS[BM25 search]
    BI --> BS
    VS --> F[RRF by chunk_id<br/>constant 60]
    BS --> F
    F --> DD[Parent document dedup<br/>inside RRF call]
    DD --> SELECT[Select by RRF threshold / max chunks]
    SELECT --> ORDER[Order by RRF score]
    ORDER --> RC[Semantic query/chunk similarity check]
    RC -->|relevant chunks| CB[Assemble context<br/>GPT-4o tokenizer, max 4000]
    RC -->|none pass threshold| ABSTAIN[insufficient_relevance response]
    CB --> PB[Build grounded prompt]
    PB --> GROQ[Groq chat completions]
    GROQ --> ANSWER[Answer + source metadata]
    CB -->|empty context| EMPTY[no_context response]
  end
  subgraph evaluation[Offline retrieval evaluation]
    Q[Queries Parquet] --> J[Keep 300 judged queries]
    QR[Qrels TSV] --> J
    JSONL --> METHODS[Full candidate rankings]
    EMB --> METHODS
    J --> METHODS
    METHODS --> DEDUP[Max-scoring chunk per parent document]
    DEDUP --> METRICS[Recall@K / Precision@K / MRR@K]
    METRICS --> FAIL[Failure-analysis CSV]
  end
```

The interactive path builds a BM25 index from chunks when `HybridRetriever` is initialized; it does not load a persisted BM25 artifact. Dense embeddings are loaded from the NumPy artifact. Evaluation is a separate process and does not evaluate generated answers.

## Document ingestion and embeddings

```mermaid
flowchart LR
  C[data/raw/corpus/*.parquet] --> L[load_documents<br/>string conversion / strip]
  L --> V[validate_documents<br/>drop blank IDs/text, duplicate IDs<br/>collapse whitespace]
  V --> S[RecursiveCharacterTextSplitter<br/>1000-char chunks / 150 overlap]
  S --> R[Chunk records<br/>chunk_id + parent document_id<br/>title, text, metadata]
  R --> W[save_chunks: JSONL]
  W --> J[data/processed/chunks.jsonl]
  J --> E[SentenceTransformer<br/>all-MiniLM-L6-v2]
  E --> N[normalize_embeddings=True<br/>384 dimensions]
  N --> NP[data/processed/embeddings.npy]
```

`src/main.py` runs load, validation, chunking, persistence, and reload verification. `src/search_runners/run_vector_search.py` reuses an existing embeddings file or generates one when absent, then checks its shape against `(chunk_count, 384)`. The check does not prove that the rows still correspond to the current chunk order or model version.

## Vector, BM25, and RRF retrieval

```mermaid
flowchart TD
  Q[Processed query] --> QE[SentenceTransformer query vector<br/>normalized]
  EMB[Stored chunk vectors] --> VS[Exact matrix-vector dot product]
  QE --> VS
  CHUNKS[chunks.jsonl loaded as records] --> TOK[Lowercase regex tokenization<br/>\\b\\w+\\b]
  Q --> TOKQ[Tokenize query]
  TOK --> BI[BM25Okapi index]
  BI --> BS[BM25 scores over all chunks]
  TOKQ --> BS
  VS --> VR[Top candidate chunks<br/>default candidate_k 20]
  BS --> BR[Top candidate chunks<br/>default candidate_k 20]
  VR --> RRF[RRF by chunk_id<br/>sum 1 / (60 + rank)]
  BR --> RRF
  RRF --> SORT[Sort descending by rrf_score]
  SORT --> DEDUP[Skip seen parent document IDs]
  DEDUP --> TOP[Return first top_k unique documents]
```

The RAG retriever sets `candidate_k = min(max(configured_candidate_k, top_k), chunk_count)`, calls vector and BM25 search with that candidate count, then calls `reciprocal_rank_fusion(..., k=60, deduplicate_documents=True)`. The helper fuses chunk IDs and attaches `rrf_score`. It does not add vector and BM25 raw scores. The standalone hybrid runner uses 10 candidates per method and prints five results.

## Retrieval evaluation flow

```mermaid
flowchart LR
  Q[Query Parquet] --> JOIN[Normalize IDs to strings]
  QR[Qrels TSV<br/>339 judgments / 300 query IDs] --> JOIN
  JOIN --> J[Evaluate judged queries only]
  CH[All 10302 chunks] --> V[Vector ranking over all chunks]
  EM[10302 x 384 embeddings] --> V
  J --> V
  CH --> B[BM25 ranking over all chunks]
  J --> B
  V --> H[Hybrid RRF ranking<br/>deduplicate_documents=False]
  B --> H
  V --> POLICY[Max-score chunk per parent document]
  B --> POLICY
  H --> POLICY
  POLICY --> MET[Recall@5, Precision@5, MRR@5<br/>Recall@10, Precision@10, MRR@10]
  MET --> AVG[Macro-average over judged queries]
  AVG --> OUT[Printed aggregate results]
  V --> FA[Failure analysis at K=10]
  B --> FA
  H --> FA
  FA --> CSV[retrieval_failure_analysis.csv]
```

The evaluator sets the candidate count to the full chunk count for each method. It maps each retrieved chunk to its parent `document_id` by choosing the highest-scoring chunk, then computes metrics against qrels document IDs. The failure-analysis file stores per-query top-10 IDs and values, which also permits recomputing the reported aggregates without rerunning retrieval.

## Complete RAG request sequence

```mermaid
sequenceDiagram
  actor User
  participant RP as RAGPipeline
  participant QP as QueryProcessor
  participant HR as HybridRetriever
  participant EM as Shared embedding model
  participant VS as VectorSearch
  participant BM as BM25Search
  participant RF as RRF
  participant CS as Context selector / orderer
  participant RC as RelevanceChecker
  participant CB as ContextBuilder / TokenManager
  participant PB as PromptBuilder
  participant GL as GroqLLM

  User->>RP: ask(query)
  RP->>QP: process_query(query)
  QP-->>RP: normalized query
  RP->>HR: retrieve(query, top_k)
  HR->>QP: process_query(query) again
  QP-->>HR: normalized query
  HR->>EM: encode query (normalized)
  EM-->>HR: query embedding
  HR->>VS: score all stored embeddings
  VS-->>HR: ranked vector candidates
  HR->>BM: rank lexical candidates
  BM-->>HR: ranked BM25 candidates
  HR->>RF: fuse by chunk_id (k=60)
  Note over RF: Deduplicate parent documents during fused traversal
  RF-->>RP: top_k unique chunks/documents
  alt No retrieved results
    RP-->>User: no_context, empty sources
  else Results exist
    RP->>CS: select by min_rrf_score, cap at top_k
    CS-->>RP: selected chunks
    RP->>CS: sort by descending rrf_score
    CS-->>RP: ordered chunks
    RP->>RC: compare query and chunk embeddings
    RC->>EM: encode query and chunk texts (normalized)
    EM-->>RC: embeddings
    RC-->>RP: similar chunks + max similarity
    alt No chunk meets threshold 0.35
      RP-->>User: insufficient_relevance, empty sources
    else Relevant chunks exist
      RP->>CB: assemble within max_context_tokens=4000
      Note over CB: Counts formatted context and source headers using tiktoken gpt-4o encoding
      CB-->>RP: context, token_count, [S1..Sn] source metadata
      alt Context is empty
        RP-->>User: no_context, empty sources
      else Context available
        RP->>PB: build_rag_prompt(query, context)
        PB-->>RP: system_prompt + user_prompt
        RP->>GL: generate(prompts)
        GL-->>RP: generated answer
        RP-->>User: success, answer + source metadata
      end
    end
  end
```

## Context filtering, order, relevance, and abstention

```mermaid
flowchart TD
  R[HybridRetriever results<br/>already parent-deduplicated and top-K] --> S[select_context<br/>rrf_score >= min_rrf_score<br/>take max_chunks]
  S --> O[order_context<br/>descending rrf_score]
  O --> C[RelevanceChecker<br/>cosine(query, chunk) from normalized embeddings]
  C -->|No scores >= 0.35| I[Return insufficient_relevance<br/>no LLM call / no sources]
  C -->|One or more pass| F[Keep passing chunks]
  F --> B[assemble_context<br/>source IDs + token budget]
  B -->|Context empty| N[Return no_context<br/>no LLM call / no sources]
  B -->|Context non-empty| P[Build grounded prompt]
  P --> G[Groq generate]
  G --> A[Return answer and source metadata]
```

In the default path, `min_rrf_score=0.0`; RRF scores are positive, so this does not filter candidates by score. The selector's maximum is `top_k`, which is also the retriever's returned limit. `context_deduplicator.deduplicate_context()` is not called by this flow. The relevance check is an embedding-similarity heuristic, not a test that the context entails or answers the user's question.
