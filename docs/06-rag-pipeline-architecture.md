# 06 — RAG pipeline architecture

The implemented RAG path starts at `src/rag/rag_pipeline.py:RAGPipeline`. It accepts optional `retriever` and `llm` objects for dependency injection, plus `top_k=5` and `max_context_tokens=4000`. Missing dependencies are constructed as `HybridRetriever()` and `GroqLLM()`. This makes orchestration testable with mocks, as shown in `tests/test_rag_pipeline.py`.

## Components and contracts

| Component | Input → output | Responsibility / source |
| --- | --- | --- |
| `process_query(query)` | string → normalized string | Type check, trim and collapse whitespace; reject empty query. `src/rag/query_processor.py` |
| `HybridRetriever.retrieve(query, top_k)` | query → ranked document dictionaries | Vector + BM25 candidate retrieval, RRF, parent deduplication. `src/rag/retriever.py` |
| `assemble_context(retrieved_chunks, max_context_tokens)` | list of records → `{"context": str, "sources": list, "token_count": int}` | Formats source-labelled passages within a token budget. `src/rag/context_builder.py` |
| `build_rag_prompt(query, context)` | strings → `{"system_prompt": str, "user_prompt": str}` | Adds context delimiters, user question, grounding and citation instructions. `src/rag/prompt_builder.py` |
| `GroqLLM.generate(system_prompt, user_prompt)` | prompts → answer string | Calls Groq chat completions at temperature 0.2. `src/rag/llm_client.py` |
| `RAGPipeline.ask(query)` | query → response dictionary | Orchestrates processing, retrieval, context, generation, and response. `src/rag/rag_pipeline.py` |

Retriever results contain `chunk_id`, `document_id`, `title`, `text`, and retrieval score fields. Context source metadata contains `source_id`, `title`, `document_id`, and `chunk_id`. `ask()` returns `{"query", "answer", "sources", "status"}`.

## Context, citations, and empty retrieval

`assemble_context()` numbers non-empty passages in order as `[S1]`, `[S2]`, etc. Each block includes title, document ID, and content. It stops before exceeding the configured character limit and does not split a passage at the limit. Source numbering and returned metadata are created together, so `[S1]` maps to the first returned source record.

If the assembled context is empty, `ask()` returns status `no_context`, a fixed no-information response, and an empty source list; it does not call the LLM. Otherwise the prompt instructs the model to use only supplied context, cite exact identifiers, identify insufficient evidence, and treat retrieved content as untrusted. Groq output is returned as answer text with the source list and status `success`.

## Groq configuration

`GroqLLM.__init__()` calls `load_dotenv()` and reads `GROQ_API_KEY` and `GROQ_MODEL`. Both are required; missing values raise `ValueError`. `Groq(api_key=...)` creates the client. The model name is configuration-driven and no specific model ID is hard-coded in source. Keep credentials in environment configuration; the repository does not include a secret manager or remote deployment layer.

`src/rag/run_rag.py` runs a command-line query loop and prints answer and source metadata. `src/rag/run_llm_test.py` is a direct Groq connectivity/sample call.

## Why needed / decisions / interview focus

RAG narrows generation to retrieved evidence and returns provenance alongside text. The pipeline separates retrieval, context formatting, prompting, and the provider client, while injection keeps orchestration independently testable. Discuss prompt injection boundaries, context-budget policy, citation mapping, empty retrieval behavior, and the difference between citation formatting and verified citation support.

Related: [sequence diagram](diagrams/05-rag-sequence-diagram.md), [end-to-end flow](07-end-to-end-data-flow.md).
