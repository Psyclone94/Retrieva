
from src.rag.rag_pipeline import RAGPipeline


def main():

    pipeline = RAGPipeline(top_k=5)

    print("\n========== RETRIEVA RAG ==========")

    while True:

        query = input("\nAsk your question (or type 'exit'): ")

        if query.strip().lower() == "exit":
            break

        try:
            result = pipeline.ask(query)

            print("\n========== ANSWER ==========\n")
            print(result["answer"])

            print("\n========== SOURCES ==========\n")

            for source in result["sources"]:
                print(
                    f"[{source['source_id']}] "
                    f"{source['title']} "
                    f"(Document ID: {source['document_id']})"
                )

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
