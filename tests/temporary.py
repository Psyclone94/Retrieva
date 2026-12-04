import pandas as pd

qrels = pd.read_csv(
    "data/raw/qrels/test.tsv",
    sep="\t"
)

print(qrels.head(10))
print("\nColumns:", qrels.columns.tolist())
print("\nTotal judgments:", len(qrels))
print("Unique queries:", qrels["query-id"].nunique())
print("Unique documents:", qrels["corpus-id"].nunique())