# 04 — BM25 and hybrid retrieval

BM25 and vector search rank chunk records using different evidence. `src/retrieval/bm25_search.py:tokenize(text)` lowercases text and extracts `\b\w+\b` tokens. `build_bm25_index(chunks)` tokenizes each chunk and constructs `BM25Okapi`; `bm25_search(query, bm25_index, chunks, k=5)` scores all indexed chunks and returns the highest-scoring records with IDs, text, title, and `score`.

BM25 is lexical: shared terms, term frequency, collection rarity, and document length influence its score. Vector search uses semantic proximity and can help with vocabulary mismatch, such as a query and relevant passage using different expressions. Exact terminology and rare names can favor lexical matching.

## Reciprocal Rank Fusion

`src/retrieval/hybrid_search.py:reciprocal_rank_fusion(result_lists, k=60, deduplicate_documents=False)` combines lists by `chunk_id`. Each occurrence contributes by rank; raw dense and BM25 scores are not mixed:

```text
RRF_score(d) = Σ over result lists 1 / (k + rank(d))
```

Ranks start at 1; configured RRF constant is 60. A chunk present in both lists accumulates both contributions. The helper optionally removes repeated parent `document_id` values while traversing the fused order. In `HybridRetriever.retrieve()`, it is called with parent deduplication enabled, then truncated to requested top-K unique documents.

```mermaid
flowchart LR
    Q[Processed query] --> V[Vector top candidates]
    Q --> B[BM25 top candidates]
    V --> F[RRF by chunk_id<br/>k = 60]
    B --> F
    F --> D[Optional parent document deduplication]
    D --> T[Top-K unique source documents]
```

The interactive path is `src/rag/retriever.py:HybridRetriever`: it loads chunks, embeddings, and the embedding model once at construction, builds BM25 once, normalizes query embeddings, and chooses `candidate_k = min(max(self.candidate_k, top_k), len(chunks))`. Its default candidate_k is 20. The standalone `src/search_runners/run_hybrid_search.py` uses 10 candidates per method and displays five unique documents.

## Why needed / decisions / interview focus

RRF lets rankings with unlike score scales contribute without calibration. Chunk-level fusion preserves passage-level evidence, while parent deduplication avoids filling the answer context with multiple passages from one article. Be ready to explain rank fusion versus score fusion, candidate recall, tokenization tradeoffs, and where deduplication belongs in a ranking pipeline.

Related: [vector search](03-embeddings-and-vector-search.md), [evaluation policy](05-retrieval-evaluation.md).
