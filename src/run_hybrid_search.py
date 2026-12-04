
from src.ingestion.storage import load_chunks
from src.embeddings.embedding_model import load_embedding_model
from src.embeddings.embedding_store import load_embeddings

from src.retrieval.vector_search import top_k_search
from src.retrieval.bm25_search import (
    build_bm25_index,
    bm25_search
)
from src.retrieval.hybrid_search import reciprocal_rank_fusion


def main():

    # 1. Load chunks and embeddings
    chunks = load_chunks()
    document_embeddings = load_embeddings()

    print(f"Loaded {len(chunks)} chunks")
    print(f"Embedding shape: {document_embeddings.shape}")

    # 2. Load embedding model
    model = load_embedding_model()

    # 3. Define query
    query = "What are the treatments for lung cancer?"

    # 4. Generate query embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # 5. Vector search
    vector_results = top_k_search(
        query_embedding,
        document_embeddings,
        chunks,
        k=10
    )

    # 6. BM25 search
    bm25_index = build_bm25_index(chunks)

    bm25_results = bm25_search(
        query=query,
        bm25_index=bm25_index,
        chunks=chunks,
        k=10
    )

    # 7. Hybrid search using RRF
    hybrid_results = reciprocal_rank_fusion(
          [vector_results, bm25_results],
           k=60,
           deduplicate_documents=True
    )

    # 8. Display Top 5 hybrid results
    print("\n========== HYBRID TOP 5 RESULTS ==========")

    for rank, result in enumerate(hybrid_results[:5], start=1):

        print(f"\nRank: {rank}")
        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")


if __name__ == "__main__":
    main()
