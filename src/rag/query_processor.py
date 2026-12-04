def process_query(query: str) -> str:
    """
    Validate and normalize a user query.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    processed_query = " ".join(query.strip().split())

    if not processed_query:
        raise ValueError("Query cannot be empty")

    return processed_query