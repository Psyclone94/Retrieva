
import json
from pathlib import Path

import pandas as pd


FAILURE_REPORT = "reports/retrieval_failure_analysis.csv"
CORPUS_PATH = "data/raw/corpus/corpus-00000-of-00001.parquet"
OUTPUT_PATH = "reports/complete_failure_audit.md"


def main():
    report = pd.read_csv(FAILURE_REPORT)
    corpus = pd.read_parquet(CORPUS_PATH)

    corpus["_id"] = corpus["_id"].astype(str)

    failed_queries = report[
        report["all_methods_failed"] == True
    ]

    document_lookup = corpus.set_index("_id").to_dict("index")

    output = [
        "# RETRIEVA - Complete Failure Audit",
        "",
        f"Total complete failures: {len(failed_queries)}",
        "",
    ]

    for _, row in failed_queries.iterrows():

        query_id = str(row["query_id"])
        query = row["query"]

        relevant_ids = json.loads(
            row["relevant_document_ids"]
        )

        output.extend([
            "---",
            "",
            f"## Query ID: {query_id}",
            "",
            f"**Query:** {query}",
            "",
            "**Ground-truth documents:**",
            "",
        ])

        for document_id in relevant_ids:

            document = document_lookup.get(str(document_id))

            if document is None:
                output.extend([
                    f"### Document {document_id}",
                    "",
                    "DOCUMENT NOT FOUND IN CORPUS",
                    "",
                ])
                continue

            output.extend([
                f"### Document ID: {document_id}",
                "",
                f"**Title:** {document['title']}",
                "",
                "**Full text:**",
                "",
                str(document["text"]),
                "",
            ])

        # Include retrieval results for comparison.
        for method in ["vector", "bm25", "hybrid"]:
            retrieved_ids = json.loads(
                row[f"{method}_retrieved_ids"]
            )

            output.extend([
                f"**{method.upper()} retrieved IDs:**",
                "",
                ", ".join(retrieved_ids),
                "",
            ])

    output_file = Path(OUTPUT_PATH)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    output_file.write_text(
        "\n".join(output),
        encoding="utf-8",
    )

    print("Complete failures:", len(failed_queries))
    print("Audit report generated:", output_file)


if __name__ == "__main__":
    main()
