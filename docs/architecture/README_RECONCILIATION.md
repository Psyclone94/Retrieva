# README Reconciliation

This comparison covers the three files named README in the repository: root `README.md`, root `README_RETRIEVA_latest.md`, and `docs/README.md`. Application source and current artifacts were used to resolve claims. None of the existing README files was modified during this audit.

## Purpose and scope

| File | Observed purpose | Actual scope |
| --- | --- | --- |
| `README.md` | Older portfolio/interview-oriented project explanation, numbered Steps 1–5, install/run instructions, large Q&A, and Phase 2 plan. | Detailed learning narrative, but implementation status and roadmap have not kept pace with source. |
| `README_RETRIEVA_latest.md` | Intended current end-to-end implementation overview, dataset/artifacts, architecture, recorded retrieval metrics, RAG, commands, limitations, and roadmap. | Best existing overview and source for the latest recorded metrics, but parts of the RAG status and audit history are now stale or unsupported. |
| `docs/README.md` | Index into the seven subsystem documents and diagrams. | Navigation only; it does not claim feature status or maintain a roadmap. |

The new [master documentation](RETRIEVA_MASTER_DOCUMENTATION.md) is the audited source of truth for this snapshot. `README_RETRIEVA_latest.md` should not be treated as fully current until the listed discrepancies are corrected in a future documentation change.

## Material contradictions and corrections

| Topic | Root `README.md` | `README_RETRIEVA_latest.md` | Source/artifact finding and treatment |
| --- | --- | --- | --- |
| Project stage | Says repository implements Steps 1–5 and frames RAG as future Step 7. | Describes hybrid retrieval and Groq RAG as implemented. | RAG code is present and wired in `src/rag/rag_pipeline.py`; root README's plan predates implementation. Retain RAG as implemented, while separating answer-level evaluation as pending. |
| Retrieval metrics | Says only Recall is implemented; Precision/MRR pending. | Lists Recall, Precision, MRR and corrected baseline. | `metrics.py` implements all three, and evaluator computes them. Root status is obsolete. |
| Evaluation fairness | Says document ranking is inconsistent and baselines not fair. | Says corrected results use consistent max-scoring-chunk aggregation. | Current evaluator applies the same `deduplicate_documents()` policy to all three methods. Failure-report IDs reproduce the latest table exactly. Root fairness warning is historical. |
| Recorded numbers | Older Recall-only values: Vector .7059/.7750, BM25 .6931/.7421, Hybrid .7534/.8277 at K=5/10. | Full corrected table: Vector R .7357/.7973, P .1613/.0903, MRR .5948/.6022; BM25 R .6964/.7465, P .1493/.0813, MRR .5913/.5991; Hybrid R .7337/.7907, P .1600/.0887, MRR .6360/.6425. | Recomputing all metrics from 300 rows in `reports/retrieval_failure_analysis.csv` yields the latter table after four-decimal rounding. The older values do not match the current saved report and should be retained only as historical values if needed. |
| Failure analysis | Says `failure_analysis.py` is empty and analysis is not implemented. | Says it writes a 35-case failure report. | `src/evaluation/failure_analysis.py` is implemented. The stored report has 300 rows and 35 zero-Recall@10 all-method cases. Root claim is outdated. |
| Manual qrels review | Mentions investigation as future work. | Says query 13 was manually confirmed; other candidates unverified. | `create_manual_audit.py` labels rows provisional; the current 15-row CSV across 14 queries has every `review_status` set to `pending`. Current evidence does not confirm query 13; treat its status as NEEDS VERIFICATION. |
| Context selection/order | Root README predates the modules. | Says selector, orderer, and other context helpers exist but are not wired into RAG. | Current `RAGPipeline.ask()` calls `select_context()` and `order_context()`, then relevance checking. The latest README's integration claim is stale. |
| Context deduplication | Not described as implemented. | Groups it with standalone context helpers. | `deduplicate_context()` exists and has tests, but no production call site uses it. It remains standalone. |
| Relevance check and abstention | Not described as implemented. | Does not include these current request stages in its numbered flow or status. | `RelevanceChecker` is called in the RAG request path; threshold failure returns `insufficient_relevance`. This is a semantic-similarity heuristic, not evaluated answerability. |
| Token budget | Root README predates token-based assembly. | Correctly names `max_context_tokens` in pipeline description but later says selector/order/dedup are not wired. | Context builder counts the formatted context and headers using the GPT-4o `tiktoken` encoding. It does not count system/user prompt or generation tokens and may not match configured Groq model. |
| Dependencies | Claims `requirements.txt` declares only `rank-bm25`. | Claims rank-bm25, Groq, and python-dotenv are declared. | Current file also declares `tiktoken`, but omits imported Pandas, PyArrow, NumPy, LangChain Text Splitters, Sentence Transformers, and pytest; dependencies are unpinned. Both README dependency descriptions are stale/incomplete. |
| Tests | Lists only a few tests and says no complete pipeline tests. | Mentions broader tests but says the context pipeline helpers are not integrated. | There are 14 `test_*.py` modules with 68 test functions, including mocked RAG orchestration and helper tests. `test_embeddings.py` executes at import and has no test functions. The full suite was not run in this audit. |
| CLI paths | Reflects earlier runner locations in `src/`. | Uses current `src.search_runners` commands. | Runners are now under `src/search_runners/`; current commands are module paths there. |

## Claims not established by repository evidence

- **Live Groq model/provider operation:** code and environment-variable contract exist, but this audit did not inspect `.env` or call Groq. The actual configured model is not verified.
- **Answer grounding/citation correctness:** prompt instructions and source mapping exist, but no answer evaluator verifies claim support or citation validity.
- **Out-of-domain rejection and the 0.35 gate:** no benchmark/calibration evidence was found. A check in source proves code behavior, not its quality.
- **RAG production readiness:** no API, React UI, deployment, observability, or service-level security implementation was found.
- **Manual confirmation of query 13:** current CSV state is pending; prior narrative alone is insufficient evidence.
- **Repeatability of model results:** the metric table can be reconstructed from saved IDs, but no run manifest captures code revision, model revision, environment, or artifact hashes.

## What is retained, corrected, consolidated, and treated as historical

### Retained

- The root README's explanations of ingestion, chunking, embeddings, BM25, RRF, qrels, and interview concepts remain useful learning material.
- The latest README's verified dataset counts, architecture overview, corrected metric table, RAG/Groq description, and manual-audit workflow are useful after correcting its stale integration statements.
- `docs/README.md` remains a valid navigation index to detailed subsystem docs.
- Historical baseline values and the prior “fairness correction pending” discussion are useful as history, but not as current status.

### Corrected in the new authoritative docs

- Feature status is based on current source call paths, not file presence alone.
- Retrieval metrics are separated from answer/context/abstention evaluation.
- The latest metric table is explicitly reconstructed from the saved per-query CSV; no new retrieval run is claimed.
- The manual relevance review is listed as pending because every current audit row is pending.
- Context selection, ordering, and semantic relevance filtering are shown as integrated; exact-text context deduplication is shown as unused.
- The token budget, tokenizer, dependencies, tests, provider behavior, and artifact-alignment limits are stated from actual code.

### Consolidated deliverables

- [Master documentation](RETRIEVA_MASTER_DOCUMENTATION.md): implementation reference, evidence, metrics, and status matrix.
- [Architecture](RETRIEVA_ARCHITECTURE.md): six execution diagrams that reflect actual code paths.
- [Technical audit](RETRIEVA_TECHNICAL_AUDIT.md): severity-ranked risks and recommendations.
- [Roadmap](RETRIEVA_ROADMAP.md): completed work, relevance review in progress, and sequenced future work.

The existing files are left intact by this reconciliation. Their contradictions are documented here rather than silently rewriting their history.
