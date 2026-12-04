
def assemble_context(
    retrieved_chunks: list[dict],
    max_context_chars: int = 12000
) -> dict:
    """
    Assemble retrieved chunks into LLM-ready context.
    """

    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be greater than zero")

    context_parts = []
    sources = []
    current_length = 0
    separator = "\n\n"

    for chunk in retrieved_chunks:

        text = chunk["text"].strip()

        if not text:
            continue

        source_id = f"S{len(sources) + 1}"

        source_header = (
            f"[{source_id}]\n"
            f"Title: {chunk['title']}\n"
            f"Document ID: {chunk['document_id']}\n"
            f"Content:\n"
        )

        available_chars = (
            max_context_chars
            - current_length
            - len(separator)
            - len(source_header)
        )

        if available_chars <= 0:
            break

        # Do not split a passage across the context boundary.
        if len(text) > available_chars:
            break

        formatted_source = source_header + text

        context_parts.append(formatted_source)

        sources.append({
            "source_id": source_id,
            "title": chunk["title"],
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"]
        })

        current_length += len(separator) + len(formatted_source)

    return {
        "context": separator.join(context_parts),
        "sources": sources
    }
