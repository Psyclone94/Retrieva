
def deduplicate_context(retrieved_chunks: list[dict]) -> list[dict]:
    """
    Remove exact duplicate chunks while preserving retrieval order.

    Two chunks are considered duplicates if their normalized text is identical.
    """
    seen_texts = set()
    unique_chunks = []

    for chunk in retrieved_chunks:
        text = chunk.get("text", "")

        # Normalize whitespace before comparison.
        normalized_text = " ".join(text.split())

        if not normalized_text:
            continue

        if normalized_text not in seen_texts:
            seen_texts.add(normalized_text)
            unique_chunks.append(chunk)

    return unique_chunks
