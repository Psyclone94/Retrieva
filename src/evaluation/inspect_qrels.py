import pandas as pd

QRELS_PATH = "data/raw/qrels/test.tsv"
QUERIES_PATH = "data/raw/queries/queries-00000-of-00001.parquet"


def main():
    qrels = pd.read_csv(QRELS_PATH, sep="\t")
    queries = pd.read_parquet(QUERIES_PATH)

    # Normalize IDs to strings
    qrels["query-id"] = qrels["query-id"].astype(str)
    qrels["corpus-id"] = qrels["corpus-id"].astype(str)
    queries["_id"] = queries["_id"].astype(str)

    query_id = qrels.iloc[0]["query-id"]

    matching_query = queries[
        queries["_id"] == query_id
    ]

    relevant_docs = qrels[
        qrels["query-id"] == query_id
    ]

    print("\n========== QUERY ==========")
    print("Query ID:", query_id)
    print("Query text:", matching_query.iloc[0]["text"])

    print("\n========== RELEVANT DOCUMENTS ==========")
    print(relevant_docs[["corpus-id", "score"]])

    print("\nNumber of relevant documents:",
          len(relevant_docs))


if __name__ == "__main__":
    main()