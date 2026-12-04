
import re
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(chunks):
    """
    Build BM25 index from document chunks.
    """

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)


def bm25_search(query, bm25_index, chunks, k=5):
    """
    Retrieve Top-K chunks using BM25.
    """

    tokenized_query = tokenize(query)

    scores = bm25_index.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:k]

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
