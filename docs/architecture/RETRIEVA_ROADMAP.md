# RETRIEVA Roadmap

This roadmap separates what source and artifacts show as completed from work that is underway or still pending. “In progress” for the relevance review means the review queue is prepared and the user has stated the review is about to begin; the current CSV itself still marks every row `pending`.

## Completed

- Local SciFact corpus loading, basic validation/normalization, recursive character chunking, and JSONL persistence.
- Local Sentence Transformer embeddings (`all-MiniLM-L6-v2`, 384 dimensions), normalized dense query/document encoding, and exact vector search.
- BM25 indexing/retrieval over chunk text.
- RRF fusion of vector and BM25 rankings, followed by parent-document deduplication in live hybrid retrieval.
- Judged-query retrieval evaluation for Recall@K, Precision@K, and MRR@K, with consistent max-scoring-chunk document aggregation across Vector, BM25, and Hybrid.
- Per-query failure analysis and a stored report; the latest saved report contains 35 zero-Recall@10 all-method cases among 300 judged queries.
- Interactive terminal RAG with query processing, hybrid retrieval, RRF-based selection/order, embedding similarity filtering, context token counting, source metadata, grounded prompting, Groq client, and no-context/insufficient-relevance branches.
- Unit tests for core query, metrics, context helpers, relevance helper, retriever wiring, and RAG orchestration. The targeted `test_rag_pipeline.py` run passed 5 tests.

“Completed” here means implemented, not that all behaviors are empirically calibrated or validated for production. See the [feature status matrix](RETRIEVA_MASTER_DOCUMENTATION.md#feature-status-matrix).

## In progress

### 1. Human relevance review of candidate qrels

Review [`reports/manual_relevance_audit.csv`](../../reports/manual_relevance_audit.csv). It contains 15 rows across 14 query IDs and is currently all `pending`. For each query/document pair, record whether the source supports/refutes the claim or is unrelated, the evidence/rationale, and any verified corpus document IDs. The generation script is `src/evaluation/create_manual_audit.py`.

Do not change the original `data/raw/qrels/test.tsv` while reviewing. Once decisions are complete, preserve the original qrels and create a separate, versioned judgment file only if the adjudication supports a correction. Re-run retrieval evaluation against both baseline and reviewed judgments and report the difference. Reconcile the older prose statement that query 13 is confirmed; current audit rows do not reflect a completed review.

## Not started: recommended implementation sequence

### 2. Make retrieval/evaluation runs reproducible

1. Add a run manifest: code revision, qrels path/hash, chunk-ID/order hash, embedding model/revision, configuration, timestamp, and dependency versions.
2. Record aggregate metric output as a machine-readable artifact alongside per-query results.
3. Keep original and human-reviewed qrels versions separate and state which set produced each table.

This establishes a trustworthy baseline before retrieval changes.

### 3. Validate retrieval and context policies

1. Add direct unit tests for BM25 tokenization/ranking and RRF formula, overlap accumulation, ties, and document deduplication.
2. Add synthetic-corpus integration tests spanning vector, BM25, fusion, document mapping, and evaluation.
3. Measure duplicate context frequency. Integrate exact-text deduplication only if it improves context without losing independent source evidence.
4. Evaluate the default RRF threshold and ordering strategies on reviewed queries. The current threshold of zero is effectively a pass-through.
5. Profile query latency and memory; reuse existing document vectors in `RelevanceChecker` if re-encoding retrieved texts is material.

### 4. Establish RAG evaluation before tuning generation

Create a fixed query set with reviewed reference evidence and answers, plus explicit out-of-domain and insufficient-evidence cases. Track at least:

- **Context precision and context recall:** whether selected passages are relevant and whether the available relevant evidence was retained.
- **Faithfulness / groundedness:** whether answer claims are supported by retrieved passages.
- **Answer relevancy:** whether the response addresses the query.
- **Citation validity and support:** whether each cited source ID exists and supports the associated claim.
- **Abstention quality:** false acceptance of unanswerable/out-of-domain queries and false abstention on answerable queries.
- **Operational measures:** latency, token usage, provider errors, and answer completeness.

Use human review for a sample; if automated or LLM-as-judge scores are added, document the judge, prompt, calibration, and human agreement. Do not treat the current 0.35 similarity gate as measured answer quality.

### 5. Harden context budget and RAG behavior

1. Align tokenizer and context window with the configured Groq model, or conservatively document approximation.
2. Reserve capacity for system/user prompt and generation, not just the formatted context.
3. Decide whether to skip an oversized passage and continue to smaller ones or stop immediately; add boundary tests.
4. Add configurable model settings, provider timeouts, retries with bounds, error mapping, and safe response validation.
5. Verify generated citation IDs and evaluate claim-to-source support.
6. Test selection, ordering, relevance rejection, empty formatted context, and all response statuses end to end with deterministic components.

### 6. Build the service and UI only after contracts stabilize

**Backend:** introduce FastAPI request/response schemas around the existing `RAGPipeline`, input bounds, authentication appropriate to deployment, rate limiting, timeouts, error responses, structured logs, tracing, and health checks.

**Frontend:** create a React interface for query/answer display, source citations and document metadata, loading/error states, and feedback. The frontend should use the backend contract and must not expose Groq credentials.

There is no FastAPI backend or React frontend in the current tree.

### 7. Production hardening and scale decisions

- Pin and complete runtime/development dependencies; establish supported Python versions and repeatable installation.
- Add CI, test isolation, artifact/data versioning, and model/config provenance.
- Review data retention and privacy because prompts and retrieved context are sent to Groq.
- Measure throughput, cold start, memory, and corpus growth before selecting an approximate/hosted vector index or persisted BM25 index.
- Add monitoring for retrieval distribution, abstention rates, citation quality, latency, provider failures, and quality regressions.

## Advanced RAG experiments (after a stable baseline)

Explore query rewriting, multi-query retrieval, metadata filtering, Cross-Encoder reranking, alternate document/chunk aggregation, and context compression. Run one controlled change at a time against the fixed retrieval and RAG evaluation sets; retain a baseline and report statistical or per-query changes rather than assuming added complexity improves quality.

## Dependency order

```mermaid
flowchart TD
  A[Complete human relevance review] --> B[Version judgments and retrieval run manifest]
  B --> C[Add BM25/RRF and end-to-end tests]
  C --> D[Measure retrieval and context policies]
  D --> E[Build answer/context/abstention evaluation set]
  E --> F[Calibrate relevance gate and token budget]
  F --> G[Harden provider and pipeline contracts]
  G --> H[FastAPI service]
  H --> I[React user interface]
  E --> J[Advanced RAG experiments]
  J --> D
  G --> K[Production monitoring and scale work]
```
