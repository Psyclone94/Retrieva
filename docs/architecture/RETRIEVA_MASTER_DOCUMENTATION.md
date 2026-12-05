# RETRIEVA Master Documentation

**Audit date:** 2026-12-05  
**Authority:** checked-in source and current data/report artifacts take precedence over earlier prose.  
**Scope:** repository architecture, implementation status, existing documentation, saved retrieval results, tests, risks, and roadmap. This audit creates documentation only; it does not change application code, tests, dependencies, datasets, or reports.

## Executive summary

RETRIEVA is a local SciFact retrieval and retrieval-augmented generation project. It loads and chunks scientific documents, persists chunk records and dense embeddings, combines exact vector search with BM25 through Reciprocal Rank Fusion, evaluates document rankings against qrels, and has a terminal RAG path that filters context using embedding similarity before sending a grounded prompt to Groq.

The retrieval evaluation and RAG orchestration are implemented. The stored 300-query failure-analysis report supports the latest documented retrieval metrics: recomputing Recall@5/10, Precision@5/10, and MRR@5/10 from its saved top-10 IDs and qrels reproduces the table in `README_RETRIEVA_latest.md` exactly. The report is a saved retrieval run; this audit did not rerun model retrieval.

The current RAG path uses context selection, RRF ordering, a semantic similarity gate, token-counted context assembly, source IDs, prompt construction, and a Groq client. The exact-text context deduplicator exists with unit tests but is not called by `RAGPipeline`. Context similarity, citation support, answer faithfulness, answer relevancy, and abstention quality have not been evaluated. Fifteen candidate qrels audit rows exist and all are marked `pending`; the human review is not recorded as complete.

## Repository inventory and evidence

The audit reviewed 36 Python source files, 14 `test_*.py` files plus `tests/temporary.py`, all three README files, the seven numbered subsystem documents and five existing diagrams, three evaluation/audit reports, five raw or processed data artifacts, and the test/dependency/ignore configuration. Generated caches, `.DS_Store` files, model weights, and `.env` contents were excluded from detailed inspection. `.env` is ignored by Git and is not tracked.

Measured local artifacts:

| Artifact / dataset | Observed state |
| --- | ---: |
| Corpus Parquet rows | 5,183 documents |
| Query Parquet rows | 1,109 queries |
| Qrels TSV rows | 339; all observed relevance scores are 1 |
| Distinct judged query IDs | 300 |
| `chunks.jsonl` records | 10,302; unique IDs and non-empty text in the checked artifact |
| `embeddings.npy` | shape `(10302, 384)` |
| `retrieval_failure_analysis.csv` | 300 query rows; 35 marked complete failures at K=10 |
| `manual_relevance_audit.csv` | 15 rows across 14 query IDs; all 15 `review_status` values are `pending` |

Raw dataset paths are `data/raw/corpus/corpus-00000-of-00001.parquet`, `data/raw/queries/queries-00000-of-00001.parquet`, and `data/raw/qrels/test.tsv`. This repository contains no dataset acquisition/versioning script; provenance beyond the local BEIR SciFact-format files is not verified here. Processed artifacts are `data/processed/chunks.jsonl` and `data/processed/embeddings.npy`.

## Actual architecture and implementation

The complete flow and six code-matched Mermaid diagrams are in [RETRIEVA_ARCHITECTURE.md](RETRIEVA_ARCHITECTURE.md). This section records component behavior and important boundaries.

### Data ingestion

`src/ingestion/inspect_dataset.py` is a diagnostic script for corpus, queries, and qrels. `src/ingestion/document_loader.py:load_documents()` reads the corpus Parquet file, casts `_id`, title, and text to strings, strips surrounding whitespace, and adds `metadata.source = "scifact"`. `validate_documents()` removes empty ID/text and duplicate IDs and collapses whitespace in title and text. It does not validate a schema or safely distinguish nulls before `str()` conversion; null values can become the non-empty text `"nan"`.

`src/ingestion/chunker.py:chunk_documents()` uses LangChain `RecursiveCharacterTextSplitter` with `chunk_size=1000`, `chunk_overlap=150`, and separators `['\n\n', '\n', '. ', ' ', '']`. These are character counts, not token counts. Chunk IDs are `<document_id>_chunk_<zero-based-index>`; every chunk retains parent document ID, title, text, and metadata. `src/ingestion/storage.py` writes one UTF-8 JSON object per line to `data/processed/chunks.jsonl`. `src/main.py:main()` performs load, validation, chunk, persist, and reload verification.

### Embeddings and vector retrieval

`src/embeddings/embedding_model.py` loads `sentence-transformers/all-MiniLM-L6-v2`, which emits 384-dimensional embeddings. `src/search_runners/run_vector_search.py` encodes chunks and queries with `normalize_embeddings=True`, persists new vectors through `embedding_store.save_embeddings()`, and loads existing vectors when present. It validates matrix rank and shape `(len(chunks), 384)`, but not a corpus fingerprint, row identity, model version, or actual vector norms when reusing an artifact. Regenerate embeddings whenever chunks are changed, reordered, or encoded with a different model.

`src/retrieval/vector_search.py:top_k_search()` calculates `np.dot(document_embeddings, query_embedding)` for all rows and sorts with `np.argsort`; it returns score-bearing chunk records. This equals cosine similarity only when both sides are normalized. Search is exact, in-memory, and sorts the entire result array. There is no ANN/vector database index. `cosine_similarity()` separately computes normalized cosine and rejects a zero denominator; its tests do not test `top_k_search()` ranking.

### BM25, hybrid retrieval, RRF, and deduplication

`src/retrieval/bm25_search.py:tokenize()` lowercases and extracts `\b\w+\b` tokens. `build_bm25_index()` constructs `BM25Okapi` from every chunk at runtime; `bm25_search()` scores all indexed chunks and sorts them. Tokenization has no stemming, stopword handling, or domain-specific normalization.

`src/retrieval/hybrid_search.py:reciprocal_rank_fusion()` merges by `chunk_id` and sums `1 / (k + rank)` contributions, with rank starting at 1 and default/used RRF constant 60. It does not combine raw BM25 and dense scores. `HybridRetriever` requests at least 20 candidates per method by default (bounded by chunk count and `top_k`), calls RRF with parent-document deduplication enabled, then returns the first `top_k` unique documents.

Document-level deduplication is not applied twice in either main path: interactive RAG deduplicates parent documents while traversing RRF output; evaluation disables that RRF option and applies `metrics.deduplicate_documents()` once using the highest chunk score per document. `context_deduplicator.deduplicate_context()` removes exact normalized-text duplicates, but no production call site uses it. It is a distinct policy from parent-document deduplication.

### Retrieval evaluation and recorded results

`src/evaluation/evaluate_retrieval.py:load_evaluation_data()` normalizes query/document IDs to strings, groups qrels corpus IDs per query, and evaluates only the 300 judged queries. All 10,302 chunks are candidates for each method. Chunk results are mapped to qrels documents by retaining the highest-scoring chunk for each `document_id`; Vector/BM25 use `score`, Hybrid uses `rrf_score`. The same document policy is used for all three methods. `evaluate_method()` macro-averages Recall@K, Precision@K, and MRR@K at K=5 and K=10, so each judged query has equal weight. Precision uses K as denominator even when fewer than K results exist.

Latest recorded and artifact-reconstructed metrics:

| Method | Recall@5 | Precision@5 | MRR@5 | Recall@10 | Precision@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 0.7357 | 0.1613 | 0.5948 | 0.7973 | 0.0903 | 0.6022 |
| BM25 | 0.6964 | 0.1493 | 0.5913 | 0.7465 | 0.0813 | 0.5991 |
| Hybrid | 0.7337 | 0.1600 | 0.6360 | 0.7907 | 0.0887 | 0.6425 |

Verification method: the aggregates were recomputed from each report row's qrels `relevant_document_ids` and saved top-10 `*_retrieved_ids`, using the implemented metric formulas. All 18 values round to the latest README table. This verifies the saved run artifacts and the table arithmetic; it does not re-execute the retrieval models or establish future reproducibility. Older `README.md` Recall-only values (Vector 0.7059/0.7750, BM25 0.6931/0.7421, Hybrid 0.7534/0.8277) are earlier and conflict with the later artifact-consistent table.

`src/evaluation/failure_analysis.py` records per-query Recall/MRR, first relevant rank, IDs, method disagreement, and failure category to `reports/retrieval_failure_analysis.csv`. The saved report has 35 rows where all three methods have zero Recall@10. This is a failure relative to incomplete qrels at that cutoff, not proof that no relevant evidence exists. `src/evaluation/create_manual_audit.py` prepares selected suspected qrels mismatches in `reports/manual_relevance_audit.csv`; current rows are all pending. The source script calls them provisional. A prose assertion elsewhere that query 13 was confirmed is not supported by the present CSV and needs reconciliation.

Retrieval metrics do not assess generated answers, context quality, citation correctness, or abstention behavior. No answer-level evaluation dataset or evaluator is present.

### RAG execution path

`src/rag/rag_pipeline.py:RAGPipeline` accepts injected retriever, LLM, and relevance checker plus `top_k=5`, `max_context_tokens=4000`, `min_rrf_score=0.0`, and `relevance_threshold=0.35`. It defaults to `HybridRetriever`, `GroqLLM`, and a `RelevanceChecker` using the retriever's already-loaded embedding model.

1. `query_processor.process_query()` rejects non-strings and blank strings and collapses whitespace.
2. `HybridRetriever.retrieve()` processes the query again, embeds it normalized, runs vector and BM25 retrieval, fuses with RRF, deduplicates parent documents, and returns top-K records. The repeated query processing is harmless but redundant.
3. If there are no returned records, `RAGPipeline.ask()` immediately returns `no_context` and does not call the relevance checker or LLM.
4. `context_selector.select_context()` requires an `rrf_score`, filters by the configured minimum, and caps at `top_k`. The default minimum 0.0 passes all positive RRF results, so the filter is ineffective by default; the cap is normally also redundant with retriever top-K.
5. `context_order.order_context()` sorts descending by RRF score. Since the retriever already returns fused score order, the default relevance ordering generally repeats that ordering; reverse ordering is available in the helper but not selected by the pipeline.
6. `relevance_checker.RelevanceChecker.check()` embeds the query and each selected text using the shared Sentence Transformer and keeps chunks whose dot product is at least 0.35. These are normalized embeddings, so the value is cosine similarity. It is a semantic relatedness heuristic, not a test of entailment, evidence sufficiency, or answerability. No empirical threshold calibration or out-of-domain benchmark exists.
7. If no chunk passes, the pipeline returns `insufficient_relevance`, no sources, and does not call Groq. If some pass, `context_builder.assemble_context()` formats each source with `[S1]`, title, document ID, and content, retaining source metadata with the same IDs.
8. `TokenManager` uses `tiktoken.encoding_for_model("gpt-4o")`. `assemble_context()` counts the fully formatted context including source headers and separators and returns `token_count`; it stops when the next passage would exceed the configured context budget. It does not count the system prompt, user-prompt wrapper/query, or generation allowance. The configured Groq model is independent and may use a different tokenizer/context window.
9. `prompt_builder.build_rag_prompt()` instructs the model to answer only from context, cite source labels, identify missing evidence, and ignore instructions inside retrieved text. It does not parse or verify citations in the generated answer.
10. `llm_client.GroqLLM.generate()` sends system and user prompts to Groq chat completions at temperature 0.2. It reads `GROQ_API_KEY` and `GROQ_MODEL` from environment/`.env`, but has no explicit timeout, retry policy, structured output validation, or provider error translation.
11. Successful flow returns `status="success"`, generated answer, and source metadata. `run_rag.py` is a terminal loop; `run_llm_test.py` is a separate direct provider smoke script.

Context exact-text deduplication is implemented and unit-tested, but unused by `RAGPipeline`. Source IDs are assigned after the relevance filter and during formatting, so returned metadata maps each local citation ID to the corresponding source record. Citation *support* is not verified.

### Tests and testability

There are 14 pytest-discovered `test_*.py` files with 68 `test_*` functions, plus `tests/temporary.py` (a diagnostic script). `pytest.ini` sets `pythonpath = .` and `testpaths = tests`.

| Test module | What its assertions cover |
| --- | --- |
| `test_chunks.py` | Stored chunk count (10,302), unique IDs, required fields, non-empty text; depends on the local generated artifact. |
| `test_vector_search.py` | `cosine_similarity()` equal/opposite/perpendicular and zero-vector behavior; not `top_k_search()` ranking. |
| `test_metrics.py` | Recall, Precision, reciprocal rank, and max-score document deduplication. |
| `test_retriever.py` | Retriever wiring with monkeypatched loaders/searchers and invalid top-K. |
| `test_query_processor.py` | Type/blank validation and whitespace normalization. |
| `test_context_selector.py` | RRF threshold, chunk cap, invalid values, missing score. |
| `test_context_orderer.py` | Relevance/reverse order and invalid strategy. |
| `test_context_deduplicator.py` | Exact normalized-text duplicate removal and order preservation. |
| `test_token_manager.py` | Token count, budget fit/overflow, invalid budget. |
| `test_context_builder.py` | Formatting, source IDs/metadata, token count, empty input, and context budget. |
| `test_relevance_checker.py` | Similarity filtering using a deterministic mock embedding model and invalid threshold. |
| `test_prompt_builder.py` | Prompt fields, query/context inclusion, grounding phrase, basic validation. |
| `test_rag_pipeline.py` | Orchestration with mocked retriever, checker, and LLM; empty result, invalid query, source mapping, prompt context. |
| `test_embeddings.py` | No pytest test functions: model generation/printing runs at module import and manually normalizes vectors. |

The targeted pipeline command was run in the project virtual environment after the import fix and fixture updates: 5 passed. The full suite was not run during this audit. Coverage percentages were not measured. No test module directly exercises BM25 ranking, the RRF formula/rank merge, ingestion validation/chunking, evaluation aggregation end-to-end, Groq response/error behavior, or citation correctness. `test_embeddings.py` can make discovery expensive and may require model files/network because of its import-time execution.

## Feature status matrix

Status names follow the requested vocabulary. “Implemented” describes code present and integrated where indicated; it does not imply production validation.

| Feature | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Inspect local SciFact corpus, queries, qrels | IMPLEMENTED | `src/ingestion/inspect_dataset.py` | Diagnostic only. |
| Load corpus records and preserve source metadata | IMPLEMENTED | `document_loader.load_documents()` | Local Parquet input. |
| Robust null/schema validation | PARTIALLY IMPLEMENTED | `document_loader.validate_documents()` | `str()` conversion can turn null into a non-empty string; schema/types are not rigorously checked. |
| Recursive character chunking and JSONL persistence | IMPLEMENTED | `chunk_documents()`, `save_chunks()`, `load_chunks()` | Stored artifact has 10,302 chunks; chunk limits are characters. |
| 384D Sentence Transformer embeddings and persistence | IMPLEMENTED | `embedding_model.py`, `embedding_store.py`, vector runner | Existing artifact alignment/model identity not fingerprinted. |
| Exact dense vector top-K retrieval | IMPLEMENTED | `vector_search.top_k_search()` | Full matrix dot product and full sort; no approximate index. Top-K ranking lacks direct test. |
| BM25 indexing and retrieval | IMPLEMENTED | `bm25_search.py` | Rebuilt from chunks; no direct BM25 unit test. |
| RRF fusion with constant 60 | IMPLEMENTED | `hybrid_search.reciprocal_rank_fusion()` | No dedicated RRF unit test. |
| Parent-document deduplication in live retrieval | IMPLEMENTED | `HybridRetriever.retrieve()` | Occurs while traversing fused order; then top-K unique parent docs. |
| Document-level retrieval metrics | IMPLEMENTED | `evaluate_retrieval.py`, `metrics.py` | Judged-query-only; macro average; stored aggregates reproduced. |
| Retrieval failure analysis | IMPLEMENTED | `failure_analysis.py`, `reports/retrieval_failure_analysis.csv` | 35 all-method zero-Recall@10 rows in stored report. |
| Manual qrels relevance review | PARTIALLY IMPLEMENTED | `create_manual_audit.py`, `reports/manual_relevance_audit.csv` | Queue prepared; all 15 rows pending. |
| Query normalization and hybrid RAG retriever | IMPLEMENTED | `query_processor.py`, `retriever.py` | Query normalization occurs twice in request flow. |
| RRF context selection and ordering in RAG | IMPLEMENTED | `context_selector.py`, `context_order.py`, `RAGPipeline.ask()` | Default score threshold 0.0 passes all positive scores; default order repeats fused order. |
| Exact-text context deduplication in RAG flow | PARTIALLY IMPLEMENTED | `context_deduplicator.py` | Function and tests exist, but no pipeline call site. |
| Semantic relevance filter and abstention branches | PARTIALLY IMPLEMENTED | `relevance_checker.py`, `RAGPipeline.ask()` | Similarity heuristic is integrated; threshold/out-of-domain/abstention quality are unevaluated. |
| Token-counted context and source metadata | PARTIALLY IMPLEMENTED | `context_builder.py`, `token_manager.py` | Context-only budget uses GPT-4o tokenizer, not configured Groq model; prompt/output budget excluded. |
| Grounding prompt and citation label mapping | PARTIALLY IMPLEMENTED | `prompt_builder.py`, `context_builder.py` | Labels map to source metadata, but generated citation correctness/support is not checked. |
| Groq generation client | IMPLEMENTED | `llm_client.GroqLLM` | Code path exists; live provider call and configured model were not verified in this audit. |
| Interactive terminal RAG | IMPLEMENTED | `src/rag/run_rag.py` | Local CLI only. |
| Context precision/recall, faithfulness, answer relevancy, citation evaluation | NOT IMPLEMENTED | No evaluator or answer-level dataset found | Separate from retrieval metrics and relevance gate. |
| FastAPI backend / React frontend | PLANNED | No corresponding implementation files found | Not part of current system. |
| Production logging, tracing, monitoring, rate limiting, robust provider retries | NOT IMPLEMENTED | No implementation found | Hardening needed before service deployment. |

## Current limits and risks

See [RETRIEVA_TECHNICAL_AUDIT.md](RETRIEVA_TECHNICAL_AUDIT.md) for severity-ranked findings and [RETRIEVA_ROADMAP.md](RETRIEVA_ROADMAP.md) for ordered work. Highest-priority accuracy boundaries are: a semantic similarity threshold does not validate answerability; context tokens do not equal total provider input tokens; retrieval metrics do not validate generated answers; and incomplete qrels limit claims about retrieval failures.

## Related project documentation

- [Architecture diagrams and execution flows](RETRIEVA_ARCHITECTURE.md)
- [Technical audit findings](RETRIEVA_TECHNICAL_AUDIT.md)
- [Roadmap and dependencies](RETRIEVA_ROADMAP.md)
- [README reconciliation](README_RECONCILIATION.md)
- Existing detailed docs index: [`../README.md`](../README.md)
