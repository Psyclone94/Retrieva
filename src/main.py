
from src.ingestion.document_loader import (
    load_documents,
    validate_documents
)
from src.ingestion.chunker import chunk_documents
from src.ingestion.storage import save_chunks, load_chunks



def main():

    documents = load_documents()
    valid_documents = validate_documents(documents)

    chunks = chunk_documents(valid_documents)

    save_chunks(chunks)

    # Verify persistence
    loaded_chunks = load_chunks()

    print("\n--- VERIFICATION ---")
    print("Original chunks:", len(chunks))
    print("Loaded chunks:", len(loaded_chunks))
    print("First chunk:", loaded_chunks[0])


if __name__ == "__main__":
    main()
