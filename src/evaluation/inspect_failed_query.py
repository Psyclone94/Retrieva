"""Print one query where every retrieval method failed."""

import csv
import json
from pathlib import Path


REPORT_PATH = Path("reports/retrieval_failure_analysis.csv")


def format_ids(value):
    """Decode a JSON-encoded ID list for readable output."""
    return json.loads(value) if value else []


def main():
    with REPORT_PATH.open(newline="", encoding="utf-8") as report_file:
        rows = csv.DictReader(report_file)
        failed_row = next(
            (
                row
                for row in rows
                if row.get("all_methods_failed", "").strip().lower() == "true"
            ),
            None,
        )

    if failed_row is None:
        print(f"No all-methods-failed queries found in {REPORT_PATH}.")
        return

    print(f"Query: {failed_row['query']}")
    print(f"Relevant document IDs: {format_ids(failed_row['relevant_document_ids'])}")
    print(f"Vector retrieved IDs: {format_ids(failed_row['vector_retrieved_ids'])}")
    print(f"BM25 retrieved IDs: {format_ids(failed_row['bm25_retrieved_ids'])}")
    print(f"Hybrid retrieved IDs: {format_ids(failed_row['hybrid_retrieved_ids'])}")


if __name__ == "__main__":
    main()
