
import pandas as pd
from pathlib import Path


CORPUS_PATH = Path("data/raw/corpus/corpus-00000-of-00001.parquet")


def load_documents():
    # Load Parquet dataset
    corpus = pd.read_parquet(CORPUS_PATH)

    documents = []

    for _, row in corpus.iterrows():

        document_id = str(row["_id"])
        title = str(row["title"]).strip()
        text = str(row["text"]).strip()

        # Validate required fields
        if not document_id or not text:
            continue

        document = {
            "document_id": document_id,
            "title": title,
            "text": text,
            "metadata": {
                "source": "scifact"
            }
        }

        documents.append(document)

    return documents


def validate_documents(documents):
    valid_documents = []
    seen_ids = set()

    for document in documents:

        document_id = document["document_id"]
        title = document["title"]
        text = document["text"]

        # Check missing values
        if not document_id or not text:
            continue

        # Check duplicate IDs
        if document_id in seen_ids:
            continue

        # Clean whitespace
        document["title"] = " ".join(title.split())
        document["text"] = " ".join(text.split())

        seen_ids.add(document_id)
        valid_documents.append(document)

    return valid_documents



if __name__ == "__main__":
    documents = load_documents()

    valid_documents = validate_documents(documents)

    print("Original documents:", len(documents))
    print("Valid documents:", len(valid_documents))
    print("Removed documents:", len(documents) - len(valid_documents))
