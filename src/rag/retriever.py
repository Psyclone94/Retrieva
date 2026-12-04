
from src.ingestion.storage import load_chunks
from src.embeddings.embedding_model import load_embedding_model
from src.embeddings.embedding_store import load_embeddings

from src.retrieval.vector_search import top_k_search
from src.retrieval.bm25_search import build_bm25_index, bm25_search
from src.retrieval.hybrid_search import reciprocal_rank_fusion

from src.rag.query_processor import process_query


class HybridRetriever:

    def __init__(self, candidate_k: int = 20):

        # Load data and models once
        self.chunks = load_chunks()
        self.document_embeddings = load_embeddings()
        self.model = load_embedding_model()

        # Build BM25 index once
        self.bm25_index = build_bm25_index(self.chunks)

        self.candidate_k = candidate_k

        if len(self.chunks) != len(self.document_embeddings):
            raise ValueError(
                "Chunk count and embedding count do not match"
            )

        if not self.chunks:
            raise ValueError("No document chunks available")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        # Step 1: Validate and normalize query
        processed_query = process_query(query)

        # Step 2: Generate normalized query embedding
        query_embedding = self.model.encode(
            processed_query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Step 3: Determine candidate count
        candidate_k = min(
            max(self.candidate_k, top_k),
            len(self.chunks)
        )

        # Step 4: Vector retrieval
        vector_results = top_k_search(
            query_embedding=query_embedding,
            document_embeddings=self.document_embeddings,
            chunks=self.chunks,
            k=candidate_k
        )

        # Step 5: BM25 retrieval
        bm25_results = bm25_search(
            query=processed_query,
            bm25_index=self.bm25_index,
            chunks=self.chunks,
            k=candidate_k
        )

        # Step 6: Hybrid fusion
        hybrid_results = reciprocal_rank_fusion(
            [vector_results, bm25_results],
            k=60,
            deduplicate_documents=True
        )

        # Step 7: Return top-K unique documents
        return hybrid_results[:top_k]
