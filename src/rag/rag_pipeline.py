
from src.rag.query_processor import process_query
from src.rag.retriever import HybridRetriever
from src.rag.context_builder import assemble_context
from src.rag.prompt_builder import build_rag_prompt
from src.rag.llm_client import GroqLLM


class RAGPipeline:

    def __init__(
        self,
        retriever=None,
        llm=None,
        top_k: int = 5,
        max_context_tokens: int = 4000
    ):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if max_context_tokens <= 0:
            raise ValueError(
                "max_context_tokens must be greater than zero"
            )

        # Initialize components once
        self.retriever = retriever or HybridRetriever()
        self.llm = llm or GroqLLM()

        self.top_k = top_k
        self.max_context_tokens = max_context_tokens

    def ask(self, query: str) -> dict:

        # 1. Validate and normalize query
        processed_query = process_query(query)

        # 2. Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            processed_query,
            top_k=self.top_k
        )

        # 3. Assemble context and source metadata
        context_result = assemble_context(
            retrieved_chunks,
            max_context_tokens=self.max_context_tokens
        )

        context = context_result["context"]
        sources = context_result["sources"]

        # 4. Handle empty retrieval
        if not context.strip():
            return {
                "query": processed_query,
                "answer": (
                    "I could not find relevant information "
                    "in the available research documents."
                ),
                "sources": [],
                "status": "no_context"
            }

        # 5. Build prompts
        prompts = build_rag_prompt(
            query=processed_query,
            context=context
        )

        # 6. Generate grounded answer using Groq
        answer = self.llm.generate(
            system_prompt=prompts["system_prompt"],
            user_prompt=prompts["user_prompt"]
        )

        # 7. Return answer and source metadata
        return {
            "query": processed_query,
            "answer": answer,
            "sources": sources,
            "status": "success"
        }
