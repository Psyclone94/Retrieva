
def select_context(
    retrieved_chunks: list[dict],
    min_rrf_score: float = 0.0,
    max_chunks: int = 5
) -> list[dict]:

    if min_rrf_score < 0:
        raise ValueError("min_rrf_score cannot be negative")

    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than zero")

    selected_chunks = []

    for chunk in retrieved_chunks:

        score = chunk.get("rrf_score")

        if score is None:
            raise ValueError("Missing rrf_score in retrieved chunk")

        if score >= min_rrf_score:
            selected_chunks.append(chunk)

    return selected_chunks[:max_chunks]
