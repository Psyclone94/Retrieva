
from src.rag.query_processor import process_query
from src.rag.retriever import HybridRetriever
from src.rag.context_selector import select_context
from src.rag.context_order import order_context
from src.rag.relevance_checker import RelevanceChecker
from src.rag.context_builder import assemble_context
from src.rag.prompt_builder import build_rag_prompt
from src.rag.llm_client import GroqLLM


class RAGPipeline:

    def __init__(
        self,
        retriever=None,
        llm=None,
        relevance_checker=None,
        top_k: int = 5,
        max_context_tokens: int = 4000,
        min_rrf_score: float = 0.0,
        relevance_threshold: float = 0.35
    ):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if max_context_tokens <= 0:
            raise ValueError(
                "max_context_tokens must be greater than zero"
            )

        if min_rrf_score < 0:
            raise ValueError("min_rrf_score cannot be negative")

        # Initialize components once
        self.retriever = retriever or HybridRetriever()
        self.llm = llm or GroqLLM()

        # Reuse the embedding model already loaded by HybridRetriever
        self.relevance_checker = relevance_checker or RelevanceChecker(
            embedding_model=self.retriever.model,
            threshold=relevance_threshold
        )

        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.min_rrf_score = min_rrf_score

    def ask(self, query: str) -> dict:

        # 1. Validate and normalize query
        processed_query = process_query(query)

        # 2. Retrieve candidate chunks
        retrieved_chunks = self.retriever.retrieve(
            processed_query,
            top_k=self.top_k
        )

        if not retrieved_chunks:
            return {
                "query": processed_query,
                "answer": (
                    "I could not find relevant information "
                    "in the available research documents."
                ),
                "sources": [],
                "status": "no_context"
            }

        # 3. Select context using RRF scores
        selected_chunks = select_context(
            retrieved_chunks,
            min_rrf_score=self.min_rrf_score,
            max_chunks=self.top_k
        )

        # 4. Order selected chunks by relevance
        ordered_chunks = order_context(
            selected_chunks,
            strategy="relevance"
        )

        # 5. Check semantic relevance
        relevance_result = self.relevance_checker.check(
            processed_query,
            ordered_chunks
        )

        relevant_chunks = relevance_result["relevant_chunks"]

        # 6. Abstain if no relevant chunks are found
        if not relevance_result["is_relevant"]:

            return {
                "query": processed_query,
                "answer": (
                    "I could not find sufficiently relevant "
                    "information in the available research documents."
                ),
                "sources": [],
                "status": "insufficient_relevance"
            }

        # 7. Assemble context within token budget
        context_result = assemble_context(
            relevant_chunks,
            max_context_tokens=self.max_context_tokens
        )

        context = context_result["context"]
        sources = context_result["sources"]

        # 8. Handle empty context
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

        # 9. Build prompts
        prompts = build_rag_prompt(
            query=processed_query,
            context=context
        )

        # 10. Generate grounded answer
        answer = self.llm.generate(
            system_prompt=prompts["system_prompt"],
            user_prompt=prompts["user_prompt"]
        )

        # 11. Return answer and source metadata
        return {
            "query": processed_query,
            "answer": answer,
            "sources": sources,
            "status": "success"
        }
