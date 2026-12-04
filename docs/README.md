# RETRIEVA Documentation

This guide follows RETRIEVA from local BEIR SciFact files through ingestion, retrieval, evaluation, and the interactive RAG pipeline. It documents the checked-in implementation; it does not promise production services or capabilities absent from the repository.

## Reading order

1. [Project overview](01-project-overview.md)
2. [Ingestion and chunking](02-ingestion-and-chunking.md)
3. [Embeddings and vector search](03-embeddings-and-vector-search.md)
4. [BM25 and hybrid retrieval](04-bm25-and-hybrid-retrieval.md)
5. [Retrieval evaluation](05-retrieval-evaluation.md)
6. [RAG pipeline architecture](06-rag-pipeline-architecture.md)
7. [End-to-end data flow](07-end-to-end-data-flow.md)

## Diagrams

- [System architecture](diagrams/01-system-architecture.md)
- [Ingestion flow](diagrams/02-ingestion-flow.md)
- [Retrieval flow](diagrams/03-retrieval-flow.md)
- [Evaluation flow](diagrams/04-evaluation-flow.md)
- [RAG sequence](diagrams/05-rag-sequence-diagram.md)

Run commands from the repository root because paths in the scripts are relative to the current working directory. For the interactive RAG application, see [RAG architecture](06-rag-pipeline-architecture.md).
