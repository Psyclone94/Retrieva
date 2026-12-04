
def reciprocal_rank_fusion(result_lists, k=60, deduplicate_documents=False):
    """
    Combine multiple ranked result lists using RRF.
    """

    fused_scores = {}
    chunk_data = {}

    for results in result_lists:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

            chunk_data[chunk_id] = result

    ranked_chunk_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    fused_results = []
    seen_documents = set()

    for chunk_id in ranked_chunk_ids:

       result = chunk_data[chunk_id].copy()

       document_id = result["document_id"]

       if deduplicate_documents and document_id in seen_documents:
        continue

       seen_documents.add(document_id)

       result["rrf_score"] = fused_scores[chunk_id]

       fused_results.append(result)

    return fused_results
