
import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    deduplicate_documents,
)


def first_relevant_rank(retrieved_document_ids, relevant_document_ids, k=10):
    """Return the rank of the first relevant document, or None."""
    for rank, document_id in enumerate(retrieved_document_ids[:k], start=1):
        if document_id in relevant_document_ids:
            return rank

    return None


def get_best_method(method_recalls):
    """Identify the method with the highest Recall@K."""
    highest_recall = max(method_recalls.values())

    winners = [
        method
        for method, recall in method_recalls.items()
        if recall == highest_recall
    ]

    return ", ".join(winners)


def analyze_query(
    query_id,
    query_text,
    relevant_docs,
    retrieval_methods,
    candidate_k,
    k=10,
):
    """Analyze retrieval performance for one query."""

    row = {
        "query_id": query_id,
        "query": query_text,
        "relevant_document_ids": json.dumps(sorted(relevant_docs)),
    }

    retrieved_sets = {}
    method_recalls = {}

    for method_name, retrieval_function in retrieval_methods.items():

        # Retrieve candidate chunks using the existing retrieval logic.
        results = retrieval_function(query_text, candidate_k)

        score_key = "rrf_score" if method_name == "Hybrid" else "score"

        # Apply the same document-level ranking policy used in evaluation.
        document_results = deduplicate_documents(
            results,
            score_key=score_key,
        )

        retrieved_docs = [
            result["document_id"]
            for result in document_results[:k]
        ]

        recall = recall_at_k(retrieved_docs, relevant_docs, k)
        mrr = reciprocal_rank_at_k(retrieved_docs, relevant_docs, k)

        first_rank = first_relevant_rank(
            retrieved_docs,
            relevant_docs,
            k,
        )

        retrieved_sets[method_name] = set(retrieved_docs)
        method_recalls[method_name] = recall

        # Store method-specific results.
        row[f"{method_name.lower()}_recall"] = recall
        row[f"{method_name.lower()}_mrr"] = mrr
        row[f"{method_name.lower()}_first_relevant_rank"] = first_rank
        row[f"{method_name.lower()}_retrieved_ids"] = json.dumps(
            retrieved_docs
        )
        row[f"{method_name.lower()}_failed"] = recall == 0.0

    # Compare retrieval methods.
    row["best_recall_method"] = get_best_method(method_recalls)

    row["all_methods_failed"] = all(
        recall == 0.0
        for recall in method_recalls.values()
    )

    row["method_disagreement"] = not (
        retrieved_sets["Vector"]
        == retrieved_sets["BM25"]
        == retrieved_sets["Hybrid"]
    )

    # Categorize the query outcome.
    successful_methods = sum(
        recall > 0.0
        for recall in method_recalls.values()
    )

    if successful_methods == 0:
        row["failure_category"] = "complete_failure"
    elif successful_methods < len(method_recalls):
        row["failure_category"] = "partial_failure"
    else:
        row["failure_category"] = "all_methods_found_relevant"

    return row


def generate_failure_analysis(
    queries,
    relevance,
    retrieval_methods,
    candidate_k,
    k=10,
    output_path="reports/retrieval_failure_analysis.csv",
):
    """Generate a query-level retrieval failure analysis CSV."""

    analysis_rows = []

    print("\n========== RETRIEVAL FAILURE ANALYSIS ==========")

    for _, query_row in queries.iterrows():

        query_id = query_row["_id"]
        query_text = query_row["text"]

        relevant_docs = relevance[query_id]

        row = analyze_query(
            query_id=query_id,
            query_text=query_text,
            relevant_docs=relevant_docs,
            retrieval_methods=retrieval_methods,
            candidate_k=candidate_k,
            k=k,
        )

        analysis_rows.append(row)

    report = pd.DataFrame(analysis_rows)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    report.to_csv(output_file, index=False)

    # Print a concise summary.
    total_queries = len(report)

    complete_failures = int(report["all_methods_failed"].sum())
    disagreements = int(report["method_disagreement"].sum())

    print("Total queries analyzed:", total_queries)
    print("Complete failures:", complete_failures)
    print("Method disagreements:", disagreements)

    print("\nFailure categories:")
    print(report["failure_category"].value_counts())

    print("\nBest method by query:")
    print(report["best_recall_method"].value_counts())

    print(f"\nReport saved to: {output_file}")

    return report
