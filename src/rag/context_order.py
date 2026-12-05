
def order_context(
    selected_chunks: list[dict],
    strategy: str = "relevance"
) -> list[dict]:

    if strategy not in {"relevance", "reverse_relevance"}:
        raise ValueError(f"Unsupported ordering strategy: {strategy}")

    return sorted(
        selected_chunks,
        key=lambda chunk: chunk["rrf_score"],
        reverse=(strategy == "relevance")
    )
