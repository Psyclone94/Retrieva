
import pandas as pd

from src.ingestion.storage import load_chunks
from src.embeddings.embedding_model import load_embedding_model
from src.embeddings.embedding_store import load_embeddings

from src.retrieval.vector_search import top_k_search
from src.retrieval.bm25_search import build_bm25_index, bm25_search
from src.retrieval.hybrid_search import reciprocal_rank_fusion
from src.evaluation.failure_analysis import generate_failure_analysis

from src.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    deduplicate_documents,
    reciprocal_rank_at_k
)


QRELS_PATH = "data/raw/qrels/test.tsv"
QUERIES_PATH = "data/raw/queries/queries-00000-of-00001.parquet"


def load_evaluation_data():
    qrels = pd.read_csv(QRELS_PATH, sep="\t")
    queries = pd.read_parquet(QUERIES_PATH)

    # Normalize IDs before matching
    qrels["query-id"] = qrels["query-id"].astype(str)
    qrels["corpus-id"] = qrels["corpus-id"].astype(str)
    queries["_id"] = queries["_id"].astype(str)

    # Group relevant document IDs by query ID
    relevance = (
        qrels.groupby("query-id")["corpus-id"]
        .apply(set)
        .to_dict()
    )

    # Keep only queries that have relevance judgments
    evaluation_queries = queries[
        queries["_id"].isin(relevance.keys())
    ]

    return evaluation_queries, relevance


def evaluate_method(
    name,
    retrieval_function,
    queries,
    relevance,
    k,
    candidate_k,
):
    recalls = []
    precisions = []
    reciprocal_ranks = []

    score_key = "rrf_score" if name == "Hybrid" else "score"

    for _, query_row in queries.iterrows():
        query_id = query_row["_id"]
        query_text = query_row["text"]

        relevant_docs = relevance[query_id]

        # Retrieve candidate chunks
        results = retrieval_function(query_text, candidate_k)

        # Convert chunks into unique ranked documents
        document_results = deduplicate_documents(
            results,
            score_key=score_key,
        )

        retrieved_docs = [
            result["document_id"]
            for result in document_results
        ]

        # Calculate metrics for this query
        recall = recall_at_k(retrieved_docs, relevant_docs, k)
        precision = precision_at_k(retrieved_docs, relevant_docs, k)
        rr = reciprocal_rank_at_k(retrieved_docs, relevant_docs, k)
 
        reciprocal_ranks.append(rr)

        recalls.append(recall)
        precisions.append(precision)

    # Calculate macro averages after processing all queries
    average_recall = (
        sum(recalls) / len(recalls) if recalls else 0.0
    )

    average_precision = (
        sum(precisions) / len(precisions) if precisions else 0.0
    )

    average_mrr = (
        sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
   )



    print(f"{name} Recall@{k}: {average_recall:.4f}")
    print(f"{name} Precision@{k}: {average_precision:.4f}")
    print(f"{name} MRR@{k}: {average_mrr:.4f}")

    return average_recall, average_precision, average_mrr


def main():
    print("Loading evaluation data...")

    queries, relevance = load_evaluation_data()
    chunks = load_chunks()

    print("Evaluation queries:", len(queries))
    print("Chunks:", len(chunks))

    print("\nLoading embedding model and embeddings...")

    model = load_embedding_model()
    document_embeddings = load_embeddings()

    print("\nBuilding BM25 index...")

    bm25_index = build_bm25_index(chunks)

    # Vector retrieval
    def vector_retrieval(query, candidate_k):
        query_embedding = model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return top_k_search(
            query_embedding,
            document_embeddings,
            chunks,
            k=candidate_k,
        )

    # BM25 retrieval
    def bm25_retrieval(query, candidate_k):
        return bm25_search(
            query,
            bm25_index,
            chunks,
            k=candidate_k,
        )

    # Hybrid retrieval
    def hybrid_retrieval(query, candidate_k):
        vector_results = vector_retrieval(query, candidate_k)
        bm25_results = bm25_retrieval(query, candidate_k)

        return reciprocal_rank_fusion(
            [vector_results, bm25_results],
            deduplicate_documents=False,
        )

    methods = {
        "Vector": vector_retrieval,
        "BM25": bm25_retrieval,
        "Hybrid": hybrid_retrieval,
    }

    print("\n========== RETRIEVAL EVALUATION ==========")

    for k in [5, 10]:
        print(f"\n----- K = {k} -----")

        for name, retrieval_function in methods.items():
            evaluate_method(
                name=name,
                retrieval_function=retrieval_function,
                queries=queries,
                relevance=relevance,
                k=k,
                candidate_k=len(chunks),
            )

        print("\n========== GENERATING FAILURE REPORT ==========")

    generate_failure_analysis(
        queries=queries,
        relevance=relevance,
        retrieval_methods=methods,
        candidate_k=len(chunks),
        k=10,
        output_path="reports/retrieval_failure_analysis.csv",
    )


if __name__ == "__main__":
    main()
