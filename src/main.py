from src.ingestion.document_loader import (
    load_documents,
    validate_documents
)
from src.ingestion.chunker import chunk_documents

documents = load_documents()
valid_documents = validate_documents(documents)

chunks = chunk_documents(valid_documents)

print("Documents:", len(valid_documents))
print("Total chunks:", len(chunks))
print("\nFirst chunk:")
print(chunks[0])