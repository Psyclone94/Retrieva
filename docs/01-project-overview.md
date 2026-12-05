# 01 — Project overview

RETRIEVA is a Python learning and portfolio project for scientific-document search and retrieval-augmented answer generation. It ingests the BEIR SciFact corpus, indexes text passages with dense embeddings and BM25, combines rankings with Reciprocal Rank Fusion (RRF), evaluates retrieval against qrels, and uses retrieved passages to ground an answer generated through Groq.

The project addresses two related search problems: lexical search can miss relevant passages that use different wording, while semantic search can miss exact terminology. Hybrid retrieval combines their ranked candidates. The RAG layer then assembles selected passages, gives them stable source labels, and asks an LLM to answer from that context.

## Stack and data

| Area | Repository implementation |
| --- | --- |
| Language and records | Python, Pandas, JSON/JSONL |
| Source dataset | BEIR SciFact corpus, queries, and test qrels under `data/raw/` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Dense retrieval | Sentence Transformers `sentence-transformers/all-MiniLM-L6-v2`, NumPy |
| Lexical retrieval | `rank-bm25` `BM25Okapi` |
| Generation | Groq Python client; model selected by `GROQ_MODEL` |
| Configuration | `python-dotenv` reads `.env`; `GROQ_API_KEY` and `GROQ_MODEL` are required |
| Tests | pytest unit tests under `tests/` |

Dataset figures recorded by the repository: 5,183 corpus documents, 1,109 queries, 339 qrels rows across 300 judged query IDs, and 10,302 generated chunks. The qrels identify judged relevant corpus documents; they do not label every unjudged document as irrelevant.

## Implementation status

| Capability | Status | Entry points / modules |
| --- | --- | --- |
| Inspect, load, validate, normalize, chunk, and persist corpus | Implemented | `src/ingestion/`, `src/main.py` |
| Persist normalized 384-dimensional embeddings and dense search | Implemented | `src/embeddings/`, `src/retrieval/vector_search.py`, `src/search_runners/run_vector_search.py` |
| BM25 and RRF hybrid retrieval | Implemented | `src/retrieval/`, `src/search_runners/run_hybrid_search.py` |
| Recall@K, Precision@K, MRR@K and query-level failure analysis | Implemented in source | `src/evaluation/` |
| Interactive RAG orchestration, context, prompts, Groq client | Implemented in source | `src/rag/`, `src/rag/run_rag.py` |
| Production API, web UI, hosted vector database, automated quality monitoring | Not present; future work | — |

The older root `README.md` describes earlier evaluation limitations, while `README_RETRIEVA_latest.md` contains a corrected results table. The current evaluator source uses a shared document-level deduplication policy; this guide reports the corrected table from that latter README as a recorded baseline, not as a newly executed run. See [evaluation](05-retrieval-evaluation.md).

## Why this component is needed / engineering decisions / interview focus

The overview connects data preparation, retrieval quality, and generated answers into one system boundary. A useful engineering decision here is to keep searchable passage IDs while retaining parent document IDs for source attribution and qrels evaluation. For interviews, be ready to explain why hybrid retrieval helps, why evaluation units must match qrels, and how to separate a retrieval metric from answer factuality.
