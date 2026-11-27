
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:

        text_chunks = splitter.split_text(document["text"])

        for index, chunk_text in enumerate(text_chunks):

            chunk = {
                "chunk_id": f'{document["document_id"]}_chunk_{index}',
                "document_id": document["document_id"],
                "title": document["title"],
                "text": chunk_text,
                "metadata": document["metadata"]
            }

            chunks.append(chunk)

    return chunks
