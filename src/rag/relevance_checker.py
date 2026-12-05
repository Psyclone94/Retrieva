
import numpy as np


class RelevanceChecker:

    def __init__(self, embedding_model, threshold: float = 0.35):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

        self.embedding_model = embedding_model
        self.threshold = threshold

    def check(
        self,
        query: str,
        retrieved_chunks: list[dict]
    ) -> dict:

        if not retrieved_chunks:
            return {
                "is_relevant": False,
                "max_similarity": 0.0,
                "relevant_chunks": []
            }

        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        chunk_texts = [chunk["text"] for chunk in retrieved_chunks]

        chunk_embeddings = self.embedding_model.encode(
            chunk_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        similarities = np.dot(chunk_embeddings, query_embedding)

        relevant_chunks = [
            chunk
            for chunk, similarity in zip(retrieved_chunks, similarities)
            if similarity >= self.threshold
        ]

        max_similarity = float(np.max(similarities))

        return {
            "is_relevant": len(relevant_chunks) > 0,
            "max_similarity": max_similarity,
            "relevant_chunks": relevant_chunks
        }
