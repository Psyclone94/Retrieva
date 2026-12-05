# RETRIEVA — Semantic Search, Hybrid Retrieval, and RAG

This is the project's current end-to-end implementation guide and roadmap. Use it as the primary project overview; the focused documents in [`docs/`](docs/README.md) provide deeper details for each subsystem.

RETRIEVA is a Python learning and portfolio project that turns the BEIR SciFact corpus into searchable passages, combines dense semantic retrieval with BM25 lexical retrieval, evaluates rankings against SciFact qrels, and generates source-grounded answers through a Groq LLM integration.

The full architecture and development walkthrough is in the [documentation index](docs/README.md). Start with the [project overview](docs/01-project-overview.md), then follow ingestion, vector search, hybrid retrieval, [evaluation](docs/05-retrieval-evaluation.md), and the [RAG pipeline](docs/06-rag-pipeline-architecture.md).

## Current status

| Capability | Status | Implementation |
| --- | --- | --- |
| Inspect and ingest SciFact corpus | Implemented | `src/ingestion/`, `src/main.py` |
| Validate/normalize records, recursively chunk, persist JSONL | Implemented | `document_loader.py`, `chunker.py`, `storage.py` |
| Generate normalized 384-dimensional embeddings and run exact vector search | Implemented | `src/embeddings/`, `src/retrieval/vector_search.py` |
| BM25 lexical retrieval and RRF hybrid search | Implemented | `src/retrieval/bm25_search.py`, `hybrid_search.py` |
| Recall@K, Precision@K, MRR@K evaluation and failure reports | Implemented | `src/evaluation/` |
| Query processing, context assembly, citation mapping, prompt building, Groq calls, orchestration | Implemented | `src/rag/` |
| Context selection, exact-text deduplication, ordering, and token counting helpers | Implemented as standalone utilities; not yet wired into `RAGPipeline` | `src/rag/context_selector.py`, `context_deduplicator.py`, `context_order.py`, `token_manager.py` |
| Interactive terminal RAG application | Implemented | `src/rag/run_rag.py` |
| HTTP API, web interface, hosted vector database, generated-answer quality evaluation | Planned / not present | — |

## Dataset and artifacts

The local BEIR SciFact dataset files are:

| Data | Path | Purpose |
| --- | --- | --- |
| Corpus | `data/raw/corpus/corpus-00000-of-00001.parquet` | Documents with `_id`, title, and text |
| Queries | `data/raw/queries/queries-00000-of-00001.parquet` | Query IDs and query text |
| Qrels | `data/raw/qrels/test.tsv` | `query-id`, `corpus-id`, and relevance `score` |
| Processed chunks | `data/processed/chunks.jsonl` | One passage record per JSONL line |
| Processed embeddings | `data/processed/embeddings.npy` | Embedding matrix aligned by row with chunk records |

Repository figures: **5,183 corpus documents**, **1,109 queries**, **339 qrels judgments across 300 judged query IDs**, and **10,302 chunks**. Queries absent from qrels are unjudged; they must not be treated as known irrelevant.

## Architecture at a glance

```mermaid
flowchart TD
    A[SciFact corpus] --> B[Load, validate, normalize]
    B --> C[Recursive chunking<br/>1000 characters / 150 overlap]
    C --> D[chunks.jsonl]
    D --> E[Sentence Transformers<br/>all-MiniLM-L6-v2]
    E --> F[Normalized 384D vectors]
    D --> G[BM25Okapi index]
    U[User query] --> Q[Query processing]
    Q --> V[Vector search]
    Q --> L[BM25 search]
    F --> V
    G --> L
    V --> R[RRF fusion<br/>k = 60]
    L --> R
    R --> K[Top-K unique documents]
    K --> C2[Context and source labels]
    C2 --> P[Grounded prompt]
    P --> M[Groq LLM]
    M --> O[Answer + source metadata]
    X[Judged queries + qrels] --> EV[Retrieval evaluation]
    V --> EV
    L --> EV
    EV --> MET[Recall@K / Precision@K / MRR@K]
```

For readable standalone diagrams, see [system architecture](docs/diagrams/01-system-architecture.md), [ingestion](docs/diagrams/02-ingestion-flow.md), [retrieval](docs/diagrams/03-retrieval-flow.md), [evaluation](docs/diagrams/04-evaluation-flow.md), and the [RAG sequence](docs/diagrams/05-rag-sequence-diagram.md).

## Ingestion and chunking

`src/ingestion/inspect_dataset.py` prints sample rows, schemas, counts, word-count statistics, and long documents. `src/ingestion/document_loader.py:load_documents()` reads the corpus Parquet file and creates records with `document_id`, `title`, `text`, and `metadata` (`{"source": "scifact"}`). `validate_documents()` filters empty IDs/text and duplicate IDs, and collapses whitespace runs.

`src/ingestion/chunker.py:chunk_documents()` uses LangChain `RecursiveCharacterTextSplitter` with `chunk_size=1000`, `chunk_overlap=150`, and separators `\n\n`, `\n`, `. `, space, and the empty string. These limits are characters, not tokens. Each chunk has ID `<document_id>_chunk_<zero-based-index>` and carries its parent ID, title, text, and metadata. `src/ingestion/storage.py` writes and reads UTF-8 JSON Lines at `data/processed/chunks.jsonl`; `src/main.py` runs the complete ingestion and reload verification.

## Embeddings and vector search

`src/embeddings/embedding_model.py` loads `sentence-transformers/all-MiniLM-L6-v2`, which returns 384-dimensional vectors. The vector-search runner encodes chunk and query text with `normalize_embeddings=True`, saves vectors to `data/processed/embeddings.npy`, and checks the matrix shape against `(number_of_chunks, 384)`. It reuses an existing embedding file; if chunks are reordered or changed, regenerate the file so embedding rows still correspond to chunk rows.

`src/retrieval/vector_search.py:top_k_search()` uses a NumPy matrix-vector dot product and descending sort to return exact top-K chunk records with IDs, text, title, and score. With L2-normalized vectors, dot product equals cosine similarity. This is a full in-memory search rather than an approximate-nearest-neighbor index.

## BM25 and hybrid retrieval

`src/retrieval/bm25_search.py:tokenize()` lowercases and extracts tokens with `\b\w+\b`. `build_bm25_index()` creates a `BM25Okapi` index over chunk text; `bm25_search()` ranks chunks using lexical evidence. BM25 is useful for matching exact terms, while vector search can connect related wording with less lexical overlap.

`src/retrieval/hybrid_search.py:reciprocal_rank_fusion()` combines ranked results by `chunk_id` using rank contributions:

```text
RRF_score(d) = Σ 1 / (k + rank(d))
```

The configured RRF constant is `k=60`, and ranks start at 1. RRF avoids combining raw scores from unlike scales. Parent-document deduplication is optional in this helper. `src/rag/retriever.py:HybridRetriever` retrieves vector and BM25 candidates, fuses them, deduplicates parent documents, and returns the requested number of unique sources. Its default candidate pool is 20 per method, bounded by corpus size and requested top-K.

## Evaluation and recorded baseline

`src/evaluation/evaluate_retrieval.py` normalizes query and document IDs to strings, evaluates only queries present in qrels, and maps retrieved chunks to parent document IDs. For each method it retrieves the full chunk candidate ranking, then `src/evaluation/metrics.py:deduplicate_documents()` keeps the highest-scoring chunk per parent document and ranks unique documents. Vector/BM25 use `score`; Hybrid uses `rrf_score`. Metrics are calculated at document cutoffs and macro-averaged over judged queries.

| Metric | Definition |
| --- | --- |
| Recall@K | Relevant documents in top K / total relevant documents |
| Precision@K | Relevant documents in top K / K |
| MRR@K | Mean of `1 / rank` for the first relevant document within K (zero when none is found) |

The following corrected results are recorded in this README’s prior evaluation report and use the consistent document-level policy above. They are recorded project baselines, not a new run performed while updating this file.

| Method | Recall@5 | Precision@5 | MRR@5 | Recall@10 | Precision@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 0.7357 | 0.1613 | 0.5948 | 0.7973 | 0.0903 | 0.6022 |
| BM25 | 0.6964 | 0.1493 | 0.5913 | 0.7465 | 0.0813 | 0.5991 |
| Hybrid | 0.7337 | 0.1600 | 0.6360 | 0.7907 | 0.0887 | 0.6425 |

Vector has the highest reported recall and precision values; Hybrid has the highest MRR values, indicating an earlier first relevant result on average. These conclusions are specific to this dataset, configuration, and aggregation policy. Retrieval metrics do not measure generated-answer faithfulness.

`src/evaluation/failure_analysis.py` writes per-query ranking and failure details to `reports/retrieval_failure_analysis.csv`. The repository README records 35 complete-failure cases. `src/evaluation/create_manual_audit.py` prepares a separate human-review dataset at `reports/manual_relevance_audit.csv`, recorded as 15 rows across 14 candidate query IDs. Query ID `13` is described in the previous project report as a manually confirmed qrels mismatch; other candidates remain unverified. The original SciFact qrels are not modified. Failure counts and suspected label issues are limited by qrels coverage and require careful interpretation.

### Manual relevance checking (next evaluation activity)

The relevance check is a human review of candidate query/document judgments, not an automatic retrieval metric. The review queue is [`reports/manual_relevance_audit.csv`](reports/manual_relevance_audit.csv); it was prepared by `python -m src.evaluation.create_manual_audit` from the failure report and SciFact corpus. It contains the query, the original qrels document and its text, the reason it was flagged, and fields for review status, verified relevant document IDs, and reviewer notes.

For each candidate, read the claim/query and the full original document, then decide whether that document provides evidence that supports or refutes the claim (relevant), or does not address the claim (not relevant). Record the decision and rationale in the audit fields. If identifying the correct evidence requires another document, record its corpus document ID in `verified_relevant_document_ids` and explain the evidence in `review_notes`. Do not treat retrieval failure alone as proof of a bad qrels label, and do not edit `data/raw/qrels/test.tsv` during review. After reviewing the queue, summarize confirmed label issues separately and only then decide whether to create a corrected judgment set for a new evaluation run. The CSV is currently a candidate queue; its existence does not mean every row has been reviewed.

## RAG pipeline

The end-to-end implementation is in `src/rag/`:

1. `process_query()` validates the query and collapses whitespace.
2. `HybridRetriever.retrieve()` performs vector and BM25 search, RRF fusion, and parent deduplication.
3. `assemble_context()` formats ranked passages within `max_context_tokens` and assigns source IDs `[S1]`, `[S2]`, and so on. It returns the assembled context, source metadata, and `token_count`.
4. `build_rag_prompt()` creates system and user prompts instructing the model to answer from supplied context and cite sources.
5. `GroqLLM.generate()` calls the Groq chat completions API with temperature `0.2`.
6. `RAGPipeline.ask()` returns `query`, `answer`, `sources`, and `status`.

`RAGPipeline` accepts optional `retriever` and `llm` instances for dependency injection. If context is empty, it returns status `no_context`, a fixed no-information answer, and no sources without calling the LLM. Otherwise it returns status `success` with the generated answer and source metadata. `src/rag/run_rag.py` provides an interactive terminal loop.

`GroqLLM` reads `GROQ_API_KEY` and `GROQ_MODEL` after calling `load_dotenv()`. Both variables are required; the model name is configured through the environment rather than hard-coded. Store credentials in `.env` for local development; `.gitignore` excludes `.env` from Git. Never commit API keys.

### Context utilities and current integration boundary

The repository also contains reusable context helpers: `select_context()` filters hybrid results by `rrf_score` and a maximum chunk count; `deduplicate_context()` removes repeated text while preserving order; `order_context()` supports relevance and reverse-relevance ordering; and `TokenManager` counts tokens. These helpers have unit tests, but `RAGPipeline.ask()` currently passes retrieved results directly to `assemble_context()`. The builder enforces the configured token budget and returns `token_count`; the selection, deduplication, and ordering helpers are not currently part of the live RAG request path. The budget applies to assembled context text, including source headers, rather than the complete prompt or the model's combined input/output allowance.

## Installation and running

Run commands from the repository root because data and artifact paths are relative. `requirements.txt` declares `rank-bm25`, `groq`, and `python-dotenv`; the source also imports the dependencies listed below, so install them explicitly in the same environment:

```bash
python -m pip install -r requirements.txt pandas pyarrow numpy langchain-text-splitters sentence-transformers pytest
```

The Sentence Transformers model is loaded locally and may be downloaded on first use. For RAG, configure `GROQ_API_KEY` and `GROQ_MODEL` in the environment or a local `.env` file.

```bash
# Inspect raw corpus, queries, and qrels
python -m src.ingestion.inspect_dataset

# Ingest and persist chunks
python -m src.main

# Generate embeddings if needed and try vector search
python -m src.search_runners.run_vector_search

# Try BM25 and hybrid retrieval
python -m src.search_runners.run_bm25_search
python -m src.search_runners.run_hybrid_search

# Evaluate retrieval and write the failure-analysis report
python -m src.evaluation.evaluate_retrieval

# Run the interactive RAG terminal application
python -m src.rag.run_rag
```

## Tests and limitations

The test suite includes unit checks for chunk artifacts, cosine similarity, embedding experiment code, retrieval metrics, query processing, hybrid retriever wiring, context assembly, prompt building, and RAG orchestration. Some tests require generated data artifacts. `tests/test_embeddings.py` contains top-level executable experiment code rather than pytest assertion functions and may load the embedding model during discovery.

Current limitations include:

- SciFact qrels are incomplete; unjudged documents are not necessarily irrelevant.
- Evaluation is corpus-scale exact retrieval and may not scale to a much larger corpus without an indexing change.
- Document-level aggregation uses the highest-scoring chunk; another policy could change rankings.
- Null and schema validation at ingestion can be strengthened.
- Retrieval metrics do not evaluate answer faithfulness, citation support, or user satisfaction.
- Context helper modules are not yet integrated into the live RAG pipeline; context ordering, filtering, and deduplication therefore do not affect generated answers.
- The context token limit counts assembled context only, not system/user prompt overhead or generation tokens.
- There is no HTTP API, UI, streaming, hosted vector database, or production observability layer.

## Development roadmap

These items are future work, not implemented capabilities:

- Integrate context selection, deduplication, and ordering into `RAGPipeline`; define and test how these policies affect source labels and citations.
- Account for prompt overhead and model input limits when budgeting context; evaluate optional context compression.
- Evaluate generated answers for faithfulness, relevancy, context precision/recall, and citation support.
- Add an API with request/response schemas, streaming, logging, error handling, and observability.
- Explore query rewriting, multi-query retrieval, metadata filtering, and Cross-Encoder reranking, measuring each against the existing retrieval baseline.
- Benchmark corpus scale, latency, and retrieval quality before selecting infrastructure changes such as approximate or hosted vector search.

## Interview topics

Use RETRIEVA to explain document ingestion and normalization, recursive chunk boundaries and overlap, parent/child IDs, embedding normalization, exact dot-product search, BM25 and vocabulary mismatch, RRF, judged-query evaluation, macro averaging, document aggregation, retrieval failure analysis, source citation mapping, dependency injection, and the limits of prompt-based grounding.
