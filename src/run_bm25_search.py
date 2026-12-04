
from src.ingestion.storage import load_chunks
from src.retrieval.bm25_search import (
    build_bm25_index,
    bm25_search
)


def main():

    # 1. Load chunks
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")

    # 2. Build BM25 index
    print("Building BM25 index...")

    bm25_index = build_bm25_index(chunks)

    # 3. Define query
    query = "pulmonary malignancy therapeutic approaches"

    # 4. Perform BM25 search
    results = bm25_search(
        query=query,
        bm25_index=bm25_index,
        chunks=chunks,
        k=5
    )

    # 5. Display results
    print("\n========== BM25 TOP 5 RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Score: {result['score']:.4f}")


if __name__ == "__main__":
    main()
