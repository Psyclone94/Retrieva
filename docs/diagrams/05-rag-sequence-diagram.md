# RAG request sequence

```mermaid
sequenceDiagram
    actor User
    participant RP as RAGPipeline
    participant QP as QueryProcessor
    participant HR as HybridRetriever
    participant VS as VectorSearch
    participant BM as BM25Search
    participant CB as ContextBuilder
    participant PB as PromptBuilder
    participant LLM as GroqLLM

    User->>RP: ask(query)
    RP->>QP: process_query(query)
    QP-->>RP: normalized query
    RP->>HR: retrieve(query, top_k)
    HR->>QP: process_query(query)
    QP-->>HR: normalized query
    HR->>VS: top_k_search(query_embedding, embeddings, chunks, candidate_k)
    VS-->>HR: ranked vector chunk records
    HR->>BM: bm25_search(query, index, chunks, candidate_k)
    BM-->>HR: ranked lexical chunk records
    Note over HR: RRF by chunk_id, then parent document deduplication
    HR-->>RP: top-K unique document records
    RP->>CB: assemble_context(records, max_context_tokens)
    CB-->>RP: context and ordered source metadata
    alt Context is empty
        RP-->>User: no_context response, empty sources
    else Context available
        RP->>PB: build_rag_prompt(query, context)
        PB-->>RP: system_prompt and user_prompt
        RP->>LLM: generate(system_prompt, user_prompt)
        LLM-->>RP: answer text
        RP-->>User: success, answer, source metadata
    end
```

The `QueryProcessor` is explicitly called by `RAGPipeline.ask()` and again by `HybridRetriever.retrieve()`. See [RAG architecture](../06-rag-pipeline-architecture.md).
