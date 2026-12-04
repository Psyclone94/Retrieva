import pandas as pd

df = pd.read_csv("reports/manual_relevance_audit.csv")

print(
    df.groupby("query_id")["original_relevant_document_id"]
    .count()
    .sort_values(ascending=False)
)