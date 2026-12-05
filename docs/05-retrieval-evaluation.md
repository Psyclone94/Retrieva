# 05 — Retrieval evaluation

`src/evaluation/evaluate_retrieval.py` loads `data/raw/qrels/test.tsv` and the query Parquet file. It normalizes qrels `query-id` and `corpus-id`, plus query `_id`, to strings. `load_evaluation_data()` groups judged corpus IDs into a set for each query and retains only query rows present in qrels. Queries without judgments are unjudged; treating them as known non-relevant would incorrectly penalize retrieval.

Qrels are document-level, but search results are chunk-level. `src/evaluation/metrics.py:deduplicate_documents(results, score_key)` retains the highest-scoring chunk per parent `document_id`, then sorts unique documents by that score. Vector/BM25 use `score`; Hybrid uses `rrf_score`. The evaluator requests candidate rankings over `len(chunks)`, applies the shared document policy, and computes metrics at K=5 and K=10. This is a consistent max-chunk-score aggregation policy.

## Metrics and averaging

| Metric | Per-query definition | Interpretation |
| --- | --- | --- |
| Recall@K | relevant retrieved in first K / total judged relevant | Coverage of known relevant documents |
| Precision@K | relevant retrieved in first K / K | Fraction of cutoff slots relevant; denominator remains K if fewer results exist |
| Reciprocal rank@K | `1/rank` of first relevant result within K; otherwise 0 | Early appearance of one relevant item |
| MRR@K | Mean of per-query reciprocal ranks | Macro-average early relevant rank |

`recall_at_k`, `precision_at_k`, and `reciprocal_rank_at_k` implement these calculations. `evaluate_method()` averages per-query scores (macro averaging, so each judged query has equal weight) and prints Recall, Precision, and MRR for each method/cutoff.

## Recorded corrected baseline

The following table is transcribed from `README_RETRIEVA_latest.md`, which labels it corrected under the consistent document-level policy. It is a repository-recorded result; this documentation task did not rerun the model evaluation.

| Method | Recall@5 | Precision@5 | MRR@5 | Recall@10 | Precision@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 0.7357 | 0.1613 | 0.5948 | 0.7973 | 0.0903 | 0.6022 |
| BM25 | 0.6964 | 0.1493 | 0.5913 | 0.7465 | 0.0813 | 0.5991 |
| Hybrid | 0.7337 | 0.1600 | 0.6360 | 0.7907 | 0.0887 | 0.6425 |

This recorded run has Vector highest on Recall@5, Recall@10, and the two precision values; Hybrid has highest MRR at both cutoffs. These are dataset/configuration baselines, not answer-quality scores. The older root README contains earlier initial values and says fairness correction is pending; it is stale relative to the current evaluator and newer README table.

## Failure analysis and limits

`src/evaluation/failure_analysis.py:generate_failure_analysis()` reruns each method for each judged query and writes `reports/retrieval_failure_analysis.csv`. `analyze_query()` records relevant IDs, per-method recall/MRR, first relevant rank, retrieved IDs, whether each method found anything, method disagreement, best recall method, and failure category. `src/evaluation/create_manual_audit.py` prepares a pending human-review CSV for selected suspected qrels mismatches. The checked-in README records 35 complete-failure cases and 15 audit rows across 14 candidate queries; those suspected mismatches are not verified labels. Failure counts depend on qrels completeness and chosen cutoff and do not prove the retriever has no relevant content.

The code computes retrieval metrics, not generated-answer faithfulness, citation correctness, latency, or user satisfaction. The candidate human relevance audit is prepared but requires review; see the [manual relevance-checking workflow](../README_RETRIEVA_latest.md#manual-relevance-checking-next-evaluation-activity). Answer-level evaluation remains future work.

## Why needed / decisions / interview focus

Evaluation makes ranking changes measurable and aligning chunk results to qrels avoids comparing different units. Understand judged-query selection, macro versus micro averaging, the max-chunk-score policy, metric tradeoffs, and why incomplete qrels constrain conclusions.

Related: [evaluation flow diagram](diagrams/04-evaluation-flow.md), [system data flow](07-end-to-end-data-flow.md).
