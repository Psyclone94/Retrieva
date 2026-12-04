
import os

from src.ingestion.storage import load_chunks
from src.embeddings.embedding_model import load_embedding_model
from src.embeddings.embedding_store import (
    save_embeddings,
    load_embeddings
)
from src.retrieval.vector_search import top_k_search


EMBEDDINGS_PATH = "data/processed/embeddings.npy"
EXPECTED_DIMENSIONS = 384


def main():

    # 1. Load chunks
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")

    # 2. Load embedding model
    model = load_embedding_model()

    # 3. Load existing embeddings or generate new ones
    if os.path.exists(EMBEDDINGS_PATH):

        print("Loading existing embeddings...")
        document_embeddings = load_embeddings()

    else:

        print("Generating document embeddings...")

        texts = [chunk["text"] for chunk in chunks]

        document_embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        save_embeddings(document_embeddings)

    # 4. Validate embeddings
    if document_embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D matrix")

    expected_shape = (len(chunks), EXPECTED_DIMENSIONS)

    if document_embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape: {document_embeddings.shape}. "
            f"Expected: {expected_shape}. Regenerate embeddings."
        )

    print("Embedding validation successful.")

    # 5. Generate query embedding
    query = "What are the treatments for lung cancer?"

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # 6. Perform Top-K vector retrieval
    results = top_k_search(
        query_embedding,
        document_embeddings,
        chunks,
        k=5
    )

    # 7. Display results
    print("\n========== TOP 5 RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Score: {result['score']:.4f}")


if __name__ == "__main__":
    main()
