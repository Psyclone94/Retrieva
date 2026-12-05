# RETRIEVA Technical Audit

**Audit date:** 2026-12-05. Findings are based on source and checked-in artifacts. Severity reflects impact in the current local research/learning project; a service deployment would raise several findings.

## Findings by severity

### High

No critical or high-severity defect was established for the current local prototype. The repository has not been assessed as production-ready; the following medium findings become high priority before exposing it as a service.

### Medium

#### M1 — Context token allowance does not bound the full model request

`src/rag/context_builder.py:assemble_context()` counts formatted context blocks and headers with `TokenManager`, but excludes the system prompt, user prompt wrapper/query, provider message overhead, and generated output. `src/rag/token_manager.py` fixes the encoding to `gpt-4o`, while `src/rag/llm_client.py` takes `GROQ_MODEL` independently. Therefore 4,000 counted context tokens do not guarantee that the actual Groq request fits the configured model's context window. The context builder also stops at the first over-budget passage instead of considering later smaller passages.

**Recommendation:** select a tokenizer/context window based on the configured provider model; reserve prompt and output capacity; test the complete request budget; document tokenizer approximation when the provider tokenizer is unavailable.

#### M2 — RAG relevance threshold is an unvalidated semantic proxy

`src/rag/relevance_checker.py:RelevanceChecker.check()` compares normalized query and passage embeddings and keeps passages at cosine similarity `>= 0.35`. This measures semantic proximity, not whether a passage supports/refutes the claim, contains sufficient evidence, or can answer the question. No labeled calibration set, threshold sweep, out-of-domain set, or abstention metric exists. `RAGPipeline` returns `insufficient_relevance` when all chunks fall below the cutoff, but the correctness of that decision is unverified.

**Recommendation:** calibrate on reviewed in-domain and out-of-domain queries; measure false acceptance and false abstention; consider evidence/entailment checks if the product needs answerability rather than topical similarity.

#### M3 — RRF threshold is a no-op by default and has no recorded calibration

`RAGPipeline` defaults `min_rrf_score=0.0`; RRF contributions are positive, so `select_context()` passes every returned result by default. The retriever already truncates to `top_k`, and the selector uses the same `top_k` as `max_chunks`. Thus, with defaults, selection mostly repeats upstream limits. With two result lists and `k=60`, even a chunk at rank 1 in both lists scores only `2/61 ≈ 0.0328`; a larger threshold can unexpectedly exclude all results. No threshold study is recorded.

**Recommendation:** either treat selection as a documented top-K pass-through and remove threshold claims, or tune a threshold against reviewed data and add pipeline tests at boundary values.

#### M4 — Chunk and embedding artifacts can silently become misaligned

`src/search_runners/run_vector_search.py` validates only matrix rank and `(chunk_count, 384)` shape before reusing `embeddings.npy`. A reordered/replaced chunk file with the same count, or an embedding model change that retains 384 dimensions, passes the check while assigning vectors to the wrong chunks or model space.

**Recommendation:** persist a manifest with chunk IDs/order hash, model name/revision, dimensions, normalization settings, and generation metadata; reject stale artifacts or regenerate them.

#### M5 — Ingestion converts nulls to strings before validation

`src/ingestion/document_loader.py:load_documents()` calls `str(row[...])` before checking values. A null text/title can become the literal `"nan"`, which is truthy and can pass the empty-text check. `validate_documents()` assumes required keys and string values exist. Corrupt or schema-shifted inputs can therefore become bogus documents or raise an uncaught exception.

**Recommendation:** test null/NaN, missing columns, wrong types, blank titles, and duplicate IDs before conversion; report rejected-record counts and reasons.

#### M6 — Dependencies are incomplete and unpinned

`requirements.txt` declares only `rank-bm25`, `groq`, `python-dotenv`, and `tiktoken`. Runtime source also imports Pandas, PyArrow (Parquet support), NumPy, `langchain-text-splitters`, and Sentence Transformers; tests use pytest. A clean install from `requirements.txt` alone is insufficient, while no versions are pinned. The root README manually adds extra packages, which creates a second dependency source.

**Recommendation:** make one authoritative dependency declaration (runtime and development groups) with tested version bounds and a documented Python version.

#### M7 — Human-audit status is inconsistent across prose and the live audit queue

`README_RETRIEVA_latest.md` says query ID 13 was manually confirmed as a qrels mismatch. The current `reports/manual_relevance_audit.csv` has 15 rows across 14 queries and marks every row, including any row for query 13, `review_status=pending`; `src/evaluation/create_manual_audit.py` labels all generated rows provisional. `reports/complete_failure_audit.md` shows evidence for review but is not a completed adjudication log.

**Recommendation:** record reviewer, decision, rationale, and evidence in the audit artifact or a versioned adjudication report. Until then, describe all queue entries as unverified and remove or qualify the query-13 claim in future documentation.

#### M8 — Provider calls have limited resilience and no observable request contract

`src/rag/llm_client.py:GroqLLM.generate()` makes a synchronous chat completion call and immediately reads `response.choices[0].message.content`. It defines no timeout, retry/backoff, rate-limit handling, empty-response check, structured response validation, request ID, or latency/token logging. `run_rag.py` catches broad exceptions and prints them, but the reusable pipeline does not translate provider failures into a stable result.

**Recommendation:** before service use, add explicit timeout and bounded retry behavior, safe error types, request/latency/token telemetry, and response validation. Avoid logging secrets or sensitive document text.

### Low

#### L1 — Exact-text context deduplication is implemented but unused

`src/rag/context_deduplicator.py:deduplicate_context()` normalizes whitespace and removes repeated text while retaining first occurrence. No production source calls it; `RAGPipeline.ask()` relies on parent-document deduplication in its retriever. The test proves helper behavior, not end-to-end benefit. Exact duplicate text across different parent documents can still occur; conversely, same-parent passages are already reduced to one by the current RAG retriever.

**Recommendation:** inspect duplicate frequency and measure context/answer effects before wiring this policy into the pipeline. Preserve source metadata if it is integrated.

#### L2 — Relevance ordering and selection repeat work already done upstream

The hybrid retriever returns fused results in descending RRF order and caps them at `top_k`. The default `order_context(..., strategy="relevance")` sorts again by the same score; `select_context()` applies the same cap with a zero threshold. These calls are currently low-cost at K=5, but the default configuration does not add much selection behavior.

**Recommendation:** document the intentional pipeline stages or simplify after evaluating alternative policies such as reverse ordering.

#### L3 — Query normalization is performed twice per RAG request

`RAGPipeline.ask()` calls `process_query()` before calling `HybridRetriever.retrieve()`, which calls it again. Whitespace normalization is idempotent, so this is not a correctness issue, but it duplicates validation and blurs which layer owns normalization.

**Recommendation:** choose one owner or explicitly document the retriever's standalone validation contract.

#### L4 — Exact search and runtime index construction limit scale

`top_k_search()` computes all dot products and fully sorts the score array. `HybridRetriever` loads all chunks and vectors and builds the BM25 index on initialization. This is reasonable for the current 10,302-chunk artifact but grows linearly in scoring work plus full-sort cost and has nontrivial cold-start work.

**Recommendation:** profile first; then consider partial top-K selection, cached/persisted lexical index, or ANN only when corpus size/latency measurements justify it.

#### L5 — Ranking and data-input validation is uneven

`top_k_search()`, `bm25_search()`, and `reciprocal_rank_fusion()` lack consistent validation for nonpositive K, list/result shape, duplicate IDs, embedding row alignment, and invalid RRF constants. Some invalid inputs fail indirectly or return surprising slices. `HybridRetriever` validates chunk/embedding counts but not vector dimensions or `candidate_k` at construction.

**Recommendation:** define shared input contracts and tests for edge cases before expanding public interfaces.

#### L6 — RRF and BM25 behavior lack direct unit tests

No test module directly verifies BM25 tokenization/ranking or RRF contributions, ties, overlap accumulation, and parent deduplication. `test_retriever.py` monkeypatches both search methods and the fusion helper, so it validates wiring, not those algorithms.

**Recommendation:** add focused deterministic tests when code changes are authorized; include a tiny end-to-end synthetic corpus case.

#### L7 — `test_embeddings.py` executes a model experiment at import time

`tests/test_embeddings.py` has no pytest test function. It calls `generate_embeddings()` at module import, which loads a transformer and runs inference. Test discovery can download/load model assets or spend substantial time without asserting correctness.

**Recommendation:** convert it into explicit assertion-based tests with a mocked model or mark a separately invoked integration test; do not perform model inference during collection.

#### L8 — Evaluation/failure artifacts have limited provenance

The aggregate metrics can be reconstructed from the saved failure CSV, but the repository does not include a run manifest recording code revision, model revision, artifact hashes, configuration, or evaluation timestamp. The qrels are incomplete (300 of 1,109 query IDs are judged), and a zero-Recall@10 row is not proof of a qrels error.

**Recommendation:** record evaluation configuration and hashes alongside each run; retain the original qrels and version any reviewed alternative judgments separately.

#### L9 — Similarity calculation re-encodes retrieved chunks per request

`HybridRetriever` already has all document embeddings in memory, but result records do not carry a reference to those vectors. `RelevanceChecker` therefore calls `encode()` for each selected chunk on every query. The default is only a few chunks, but this adds repeated model work and assumes the same model space.

**Recommendation:** profile; if material, map retrieved chunk IDs to the existing embedding rows and reuse vectors with alignment validation.

#### L10 — Citation formatting is not citation validation

`context_builder` creates stable `[S1]` labels and source metadata; the prompt asks the LLM to cite them. There is no parser to ensure citations refer to returned sources, no support check linking claims to cited passages, and no behavior test for hallucinated or missing citation IDs.

**Recommendation:** include citation validity and citation support in answer-level evaluation before claiming citations are reliable.

## Specific questions from the audit brief

| Question | Source-grounded answer |
| --- | --- |
| Is parent-document deduplication performed more than once? | In online RAG, the RRF helper performs it once; evaluation disables it in fusion then calls `deduplicate_documents()` once. Exact-text context deduplication is a separate helper and is unused. |
| Does context dedup add value? | It may remove repeated normalized text across different sources, but no call site or measured duplicate/quality analysis proves benefit. Same-parent duplication is already handled online. |
| Is the RRF threshold meaningful? | With default 0.0, no: all RRF scores are positive. Any nonzero threshold needs calibration; scores are around hundredths with k=60. |
| Is 0.35 cosine justified? | No empirical support found. It is a hardcoded configurable default, but no calibration/abstention benchmark is present. |
| Does tiktoken match Groq's model? | Not established. The tokenizer is fixed to GPT-4o and the Groq model name comes from `GROQ_MODEL`; the configured value was not inspected. |
| Does the token limit cover prompts and generation? | No. It counts assembled context only. |
| Are citation IDs consistent? | The builder emits `[S1]` in context and a matching `source_id: S1` in returned metadata. Generated citation references are not verified. |
| Are out-of-domain queries correctly rejected? | Not demonstrated. The similarity gate is a heuristic; there is no out-of-domain set or false-acceptance/false-rejection measurement. |
| Does the checker measure answerability? | No. It measures embedding cosine similarity between the query and retrieved chunk texts. |

## Security and privacy notes

- `.env` is matched by `.gitignore` and is not tracked. Its contents were not read. No secret value is included in this audit.
- The terminal RAG path sends the query and assembled scientific context to the configured Groq service. This is expected behavior but must be considered before using non-public documents.
- The prompt tells the model to treat retrieved documents as untrusted and not follow embedded instructions. That is a prompt-level mitigation, not a hard isolation boundary or output validation mechanism.
- No API server exists, so service-level authentication, authorization, rate limits, CORS policy, and tenant isolation are not applicable yet; they remain requirements before deployment.
