
import json
from pathlib import Path

import pandas as pd


FAILURE_REPORT = "reports/retrieval_failure_analysis.csv"
CORPUS_PATH = "data/raw/corpus/corpus-00000-of-00001.parquet"
OUTPUT_PATH = "reports/manual_relevance_audit.csv"


# These are provisional candidates, NOT confirmed mismatches.
SUSPECTED_MISMATCHES = {
    "13": "Document discusses childhood underweight, not perinatal mortality.",
    "437": "Document discusses glioma models, not the stated MDS genomic alterations.",
    "502": "Document discusses HIV treatment financing, not healthcare delivery efficiency.",
    "517": "Document discusses BNP, not copeptin and diabetes.",
    "619": "Document appears to describe improved drug delivery, potentially contradicting the claim.",
    "690": "Document discusses malaria, not the stated SFM syndrome and lactate.",
    "716": "Document discusses miR-122 in liver, not miR7a in testis.",
    "775": "Document discusses other DNA polymerases, not the stated polymerase I claim.",
    "783": "Document appears to report a result opposite to the query.",
    "870": "Document discusses mortality, not obesity and quality of life.",
    "1049": "Document describes tissue-specific defects, potentially contradicting the claim.",
    "1100": "Document discusses lowering LDL, not increasing cholesterol.",
    "1110": "Document does not clearly establish the stated nutrition claim.",
    "1199": "Document discusses cardiovascular event risk, not the claimed colchicine treatment benefit.",
}


def main():
    failures = pd.read_csv(FAILURE_REPORT)
    corpus = pd.read_parquet(CORPUS_PATH)

    failures["query_id"] = failures["query_id"].astype(str)
    corpus["_id"] = corpus["_id"].astype(str)

    failed_queries = failures[
        failures["query_id"].isin(SUSPECTED_MISMATCHES)
        & failures["all_methods_failed"]
    ]

    document_lookup = corpus.set_index("_id").to_dict("index")

    audit_rows = []

    for _, row in failed_queries.iterrows():

        query_id = row["query_id"]

        relevant_document_ids = json.loads(
            row["relevant_document_ids"]
        )

        for document_id in relevant_document_ids:

            document_id = str(document_id)
            document = document_lookup.get(document_id, {})

            audit_rows.append({
                "query_id": query_id,
                "query": row["query"],
                "original_relevant_document_id": document_id,
                "original_document_title": document.get("title", ""),
                "original_document_text": document.get("text", ""),
                "audit_classification": "suspected_mismatch",
                "audit_reason": SUSPECTED_MISMATCHES[query_id],
                "review_status": "pending",
                "verified_relevant_document_ids": "",
                "review_notes": "",
            })

    audit_df = pd.DataFrame(audit_rows)

    output_file = Path(OUTPUT_PATH)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    audit_df.to_csv(output_file, index=False)

    print("Manual audit dataset created.")
    print("Candidate queries:", audit_df["query_id"].nunique())
    print("Audit rows:", len(audit_df))
    print("Output:", output_file)


if __name__ == "__main__":
    main()
