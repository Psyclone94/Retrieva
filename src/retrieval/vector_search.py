
import numpy as np

def top_k_search(
    query_embedding,
    document_embeddings,
    chunks,
    k=5
):
    """
    Retrieve top K chunks using cosine similarity.
    """

    # Calculate similarity against all document embeddings
    scores = np.dot(document_embeddings, query_embedding)

    # Get indices of top K scores
    top_indices = np.argsort(scores)[::-1][:k]

    # Prepare results
    results = []

    for index in top_indices:
        results.append({
            "chunk_id": chunks[index]["chunk_id"],
            "document_id": chunks[index]["document_id"],
            "title": chunks[index]["title"],
            "text": chunks[index]["text"],
            "score": float(scores[index])
        })

    return results


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two vectors.
    """

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    denominator = magnitude_a * magnitude_b

    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    similarity = dot_product / denominator

    return float(similarity)
