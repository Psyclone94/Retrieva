
import pandas as pd

corpus_path = "data/raw/corpus/corpus-00000-of-00001.parquet"
queries_path = "data/raw/queries/queries-00000-of-00001.parquet"
qrels_path = "data/raw/qrels/test.tsv"

# Load datasets
corpus = pd.read_parquet(corpus_path)
queries = pd.read_parquet(queries_path)
qrels = pd.read_csv(qrels_path, sep="\t")

# Inspect datasets
print("\n--- CORPUS ---")
print(corpus.head())
print("Columns:", corpus.columns.tolist())
print("Total documents:", len(corpus))

print("\n--- QUERIES ---")
print(queries.head())
print("Columns:", queries.columns.tolist())
print("Total queries:", len(queries))

print("\n--- QRELS ---")
print(qrels.head())
print("Columns:", qrels.columns.tolist())
print("Total relevance judgments:", len(qrels))

corpus["word_count"] = corpus["text"].str.split().str.len()

print("\n--- DOCUMENT STATISTICS ---")
print(corpus["word_count"].describe())

print("\n--- LONGEST DOCUMENTS ---")
print(
    corpus.nlargest(5, "word_count")[["_id", "word_count", "title"]]
)
