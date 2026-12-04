
def recall_at_k(retrieved_document_ids, relevant_document_ids, k=5):
    """
    Calculate Recall@K for a single query.
    """

    if not relevant_document_ids:
        return 0.0

    retrieved_top_k = set(retrieved_document_ids[:k])

    relevant_retrieved = (
        retrieved_top_k & relevant_document_ids
    )

    recall = len(relevant_retrieved) / len(relevant_document_ids)

    return recall

def deduplicate_documents(results, score_key="score"):
    """
    Convert ranked chunk results into ranked unique documents.

    Keep the highest-scoring chunk for each document.
    """

    best_documents = {}

    for result in results:
        document_id = result["document_id"]
        score = result[score_key]

        if (
            document_id not in best_documents
            or score > best_documents[document_id][score_key]
        ):
            best_documents[document_id] = result

    return sorted(
        best_documents.values(),
        key=lambda result: result[score_key],
        reverse=True
    )

def precision_at_k(retrieved_document_ids, relevant_document_ids, k=5):
    """
    Calculate Precision@K.

    Measures the proportion of retrieved top-K documents
    that are relevant.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_document_ids:
        return 0.0

    retrieved_top_k = retrieved_document_ids[:k]

    relevant_retrieved = (
        set(retrieved_top_k) & relevant_document_ids
    )

    return len(relevant_retrieved) / k

def reciprocal_rank_at_k(
    retrieved_document_ids,
    relevant_document_ids,
    k=10
):
    """
    Calculate Reciprocal Rank at K.

    Returns the reciprocal of the rank of the first
    relevant document. Returns 0 if none is found.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_document_ids:
        return 0.0

    for rank, document_id in enumerate(
        retrieved_document_ids[:k], start=1
    ):
        if document_id in relevant_document_ids:
            return 1.0 / rank

    return 0.0
