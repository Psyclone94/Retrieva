# 03 — Embeddings and vector search

Dense retrieval maps passages and a query into vectors, then ranks passages by vector similarity. The implementation uses Sentence Transformers locally; it does not call a hosted embedding API.

## Model, generation, persistence

`src/embeddings/embedding_model.py` defines `MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"`, `load_embedding_model()`, and `generate_embeddings(texts)`. The model produces 384 values per text. The reusable helper calls `encode(..., convert_to_numpy=True, show_progress_bar=True)` without requesting normalization. In contrast, executable search and evaluation paths explicitly set `normalize_embeddings=True` for document and query encodings.

`src/search_runners/run_vector_search.py` reads chunks, loads the model, loads `data/processed/embeddings.npy` when present or encodes chunk text and saves it using `src/embeddings/embedding_store.py:save_embeddings()`. It validates a 2D matrix with shape `(len(chunks), 384)`. The stored matrix is positional: row `i` is expected to correspond to chunk `i`, so regenerating/reordering chunks requires regenerating the embeddings.

## Ranking

`src/retrieval/vector_search.py:top_k_search(query_embedding, document_embeddings, chunks, k=5)` computes `np.dot(document_embeddings, query_embedding)`, sorts descending, and returns dictionaries containing `chunk_id`, parent `document_id`, `title`, `text`, and `score`. It searches the full in-memory matrix; this is exact brute-force top-K, not an approximate-nearest-neighbor index. `cosine_similarity(vector_a, vector_b)` provides a manual cosine calculation and raises for zero vectors.

For L2-normalized vectors, cosine similarity simplifies to a dot product:

```text
cosine(a, b) = (a · b) / (||a|| ||b||)
              = a · b        when ||a|| = ||b|| = 1
```

```mermaid
flowchart TD
    C[Chunk text] --> M[SentenceTransformer<br/>all-MiniLM-L6-v2]
    M --> N[Normalized 384D corpus vectors]
    N --> P[embeddings.npy]
    Q[User query] --> M2[Same model<br/>normalize_embeddings=True]
    M2 --> V[Query vector]
    P --> S[NumPy matrix dot product]
    V --> S
    S --> R[Sort scores descending]
    R --> K[Top-K chunk records]
```

## Why needed / decisions / interview focus

Embeddings can retrieve related meaning despite vocabulary differences. L2 normalization makes the fast dot product comparable to cosine similarity, while the current full-matrix implementation keeps the index easy to inspect at SciFact scale. Understand the embedding/cache row-alignment assumption, normalized versus unnormalized cosine, exact search complexity, and why model changes invalidate stored vectors.

Related: [hybrid retrieval](04-bm25-and-hybrid-retrieval.md), [retrieval diagram](diagrams/03-retrieval-flow.md).
