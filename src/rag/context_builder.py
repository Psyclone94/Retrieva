
from src.rag.token_manager import TokenManager


def assemble_context(
    retrieved_chunks: list[dict],
    max_context_tokens: int = 4000,
    token_manager: TokenManager | None = None
) -> dict:
    """
    Assemble retrieved chunks into LLM-ready context
    while respecting a token budget.
    """

    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be greater than zero")

    manager = token_manager or TokenManager()

    context_parts = []
    sources = []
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

        formatted_source = source_header + text

        candidate_parts = context_parts + [formatted_source]
        candidate_context = separator.join(candidate_parts)

        # Count tokens for the complete context, including headers.
        token_count = manager.count_tokens(candidate_context)

        if token_count > max_context_tokens:
            break

        context_parts.append(formatted_source)

        sources.append({
            "source_id": source_id,
            "title": chunk["title"],
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"]
        })

    return {
        "context": separator.join(context_parts),
        "sources": sources,
        "token_count": manager.count_tokens(
            separator.join(context_parts)
        )
    }
