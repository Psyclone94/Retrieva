# RETRIEVA – Semantic & Hybrid Search Engine

RETRIEVA is a learning and portfolio project that builds a search system for scientific documents. It ingests and chunks the BEIR SciFact corpus, supports dense vector retrieval and BM25 lexical retrieval, combines ranked results with Reciprocal Rank Fusion (RRF), and evaluates retrieval against relevance judgments (qrels).

The repository implements Steps 1–5 described below. The reported evaluation scores are initial baselines; a known difference in document deduplication means they are not yet a fair final comparison.

## Project progress

| Step | Status | Scope |
| --- | --- | --- |
| Step 1: ingestion and preprocessing | Implemented | Inspect and load SciFact data, validate and normalize documents, chunk, persist as JSONL, and reload chunks. |
| Step 2: embeddings and vector search | Implemented | Generate and persist normalized 384-dimensional embeddings, reuse stored embeddings, and retrieve top-ranked chunks by vector similarity. |
| Step 3: BM25 keyword retrieval | Implemented | Tokenize chunk text and rank chunks with BM25Okapi. |
| Step 4: hybrid retrieval | Implemented | Fuse vector and BM25 rankings with RRF, with optional parent-document deduplication. |
| Step 5: retrieval evaluation | Implemented; fairness correction pending | Evaluate judged queries with Recall@K. The current method comparisons use different document-level ranking policies. |

## Technology and installation

The code uses Python, Pandas and PyArrow for Parquet data, NumPy, LangChain Text Splitters, Sentence Transformers, `rank-bm25` / BM25Okapi, and pytest. `requirements.txt` currently declares only `rank-bm25`; it does not pin versions or declare the other imported packages. Install the declared package and the source/test dependencies with:

```bash
python -m pip install -r requirements.txt pandas pyarrow numpy langchain-text-splitters sentence-transformers pytest
```

The source uses local paths relative to the repository root. Run commands from that directory. The embedding model is downloaded/loaded by Sentence Transformers when first needed; this project does not configure a remote embedding service.

## Dataset

The local dataset is BEIR SciFact:

| Data | Path | Meaning |
| --- | --- | --- |
| Corpus | `data/raw/corpus/corpus-00000-of-00001.parquet` | Searchable documents with `_id`, title, and text. |
| Queries | `data/raw/queries/queries-00000-of-00001.parquet` | Query IDs and query text. |
| Qrels | `data/raw/qrels/test.tsv` | Judgments linking query IDs to corpus document IDs and relevance scores. |

The project dataset figures are **5,183 corpus documents**, **1,109 queries**, and **339 qrels rows/relevance judgments**, covering **300 unique judged query IDs**. Corpus means the documents to search, queries are the search inputs, and qrels (query relevance judgments) identify which corpus documents are relevant for a query. In this dataset, qrels uses `query-id`, `corpus-id`, and `score` columns.

## Implemented steps

### Step 1 – Data ingestion and preprocessing

`src/ingestion/inspect_dataset.py` inspects the corpus and query Parquet files and qrels TSV: it prints sample rows, columns, counts, corpus word-count statistics, and the five longest documents. It is an inspection script and does not transform the raw dataset.

`src/ingestion/document_loader.py` loads corpus records from Parquet and builds records with `document_id`, `title`, `text`, and `metadata`. It drops records with empty IDs or text and removes duplicate document IDs in `validate_documents()`. Whitespace runs in titles and text are collapsed to a single space. The loader converts source values to strings; robust handling of null values remains a limitation.

`src/ingestion/chunker.py` uses `RecursiveCharacterTextSplitter` with a **1,000-character chunk size** and **150-character overlap**. It tries paragraph breaks, line breaks, `". "`, spaces, then individual characters. Each chunk has a zero-based ID of the form `<document_id>_chunk_<index>`, retains its parent `document_id`, title, and metadata, and contains a text passage.

`src/ingestion/storage.py` writes chunks as UTF-8 JSON Lines to `data/processed/chunks.jsonl` and reads them back one line at a time. `src/main.py` runs loading, validation, chunking, persistence, then reloads and prints a sample as a persistence check. The project records **5,183 corpus documents** and **10,302 generated chunks**.

### Step 2 – Embeddings and vector search

`src/embeddings/embedding_model.py` loads `sentence-transformers/all-MiniLM-L6-v2`. Sentence Transformers encodes text locally into dense numeric vectors; this model produces **384-dimensional** embeddings. A dimension is one numeric coordinate in the vector representation. Similar meanings can map to nearby vectors even when their wording differs, so semantic retrieval can find relevant passages without requiring exact keyword overlap.

The vector-search runner encodes chunk text with `normalize_embeddings=True` and saves the resulting matrix as `data/processed/embeddings.npy`. If that file exists, `src/search_runners/run_vector_search.py` loads it instead of regenerating embeddings, then validates that it is a two-dimensional matrix of shape `(number_of_chunks, 384)`. The reusable `generate_embeddings()` helper does not itself request normalization; the executable search and evaluation paths explicitly request normalized embeddings for both corpus chunks and queries.

`src/retrieval/vector_search.py` ranks chunks by NumPy dot product. With L2-normalized vectors, dot product equals cosine similarity. Results include both `chunk_id` and parent `document_id`, allowing passage results to be traced and later grouped by source document. The same module includes a manual cosine similarity implementation that checks for a zero-vector denominator.

### Step 3 – BM25 keyword retrieval

`src/retrieval/bm25_search.py` tokenizes text using lowercase conversion and the regular expression `\b\w+\b`, builds a `BM25Okapi` index over chunk text, and returns ranked chunks with their IDs, text, and scores. BM25 is a lexical method: it scores query terms using their frequency in a passage and their distribution across the indexed collection, with document-length normalization.

Lexical matching can miss relevant passages when the query and passage use different words. This vocabulary mismatch includes synonyms and alternate expressions—for example, “lung cancer” and “pulmonary malignancy”—that may be related in meaning without sharing the same tokens.

### Step 4 – Hybrid retrieval

`src/retrieval/hybrid_search.py` implements Reciprocal Rank Fusion. It combines ranked lists by adding a contribution for each rank:

```text
RRF_score(d) = Σ 1 / (k + rank(d))
```

The configured RRF constant is **k = 60**; ranks begin at 1. RRF uses rank positions rather than adding incomparable raw vector and BM25 scores. The implementation fuses items by `chunk_id` and accumulates scores for chunks appearing in multiple lists. It can optionally deduplicate by parent `document_id` while traversing fused results. This document-level deduplication is a presentation/ranking policy applied after fusion; it does not change the RRF formula or the per-chunk score calculation.

Hybrid retrieval can combine semantic matches found by vectors with exact lexical matches found by BM25. `src/search_runners/run_hybrid_search.py` retrieves candidate chunks from both methods, fuses them, deduplicates parent documents, and prints the first five hybrid results.

### Step 5 – Retrieval evaluation

`src/evaluation/evaluate_retrieval.py` reads qrels and query Parquet data. Qrels query IDs are integers in the TSV while query IDs in the Parquet dataset are strings, so the evaluator converts both query IDs to strings before joining; it also normalizes corpus IDs. It evaluates **only queries with relevance judgments**. Queries absent from qrels are unjudged, not known-irrelevant, and must not be scored as if they had no relevant documents.

Retrieved units are chunks, while qrels refer to corpus documents. Evaluation therefore maps each retrieved chunk to its parent `document_id` before comparing the result to qrels. `src/evaluation/metrics.py` implements Recall@K for a query:

```text
Recall@K = Relevant documents retrieved in top K / Total relevant documents
```

Recall measures whether known relevant documents are retrieved (coverage); it does **not** measure whether an LLM-generated answer is factually correct.

The current run produced these **initial baseline results**, not final benchmark results:

| Retrieval method | Recall@5 | Recall@10 |
| --- | ---: | ---: |
| Vector | 0.7059 | 0.7750 |
| BM25 | 0.6931 | 0.7421 |
| Hybrid | 0.7534 | 0.8277 |

**Evaluation fairness limitation:** Vector and BM25 currently retrieve top-K chunks and then deduplicate parent document IDs. Hybrid fuses candidate lists, deduplicates parent document IDs, and then selects top-K documents. These are different document-level ranking conditions, so the three methods are not yet compared fairly. The scores above are recorded as-is and have not been corrected or recalculated; correct the ranking policy and recalculate before treating them as a fair final comparison.

`src/evaluation/inspect_qrels.py` prints one qrels query, its matching query text, and its judged relevant documents. `src/evaluation/failure_analysis.py` exists but is empty; failure analysis is not implemented.

## Architecture and data flow

```mermaid
flowchart TD
    A[SciFact Dataset] --> B[Dataset Inspection]
    B --> C[Document Loading]
    C --> D[Validation and Whitespace Normalization]
    D --> E[Recursive Chunking]
    E --> F[JSONL Persistence]
    F --> G[Chunk Loading]
    G --> H[Embedding Generation]
    H --> I[Vector Search]
    G --> J[BM25 Index]
    J --> K[BM25 Search]
    I --> L[Reciprocal Rank Fusion]
    K --> L
    L --> M[Hybrid Results]
    N[Queries] --> Q[Recall@K Evaluation]
    O[Qrels] --> Q
    P[Retrieved Document IDs] --> Q
```

The inspection step reads the raw corpus, queries, and qrels. Ingestion loads corpus documents, validates/normalizes them, chunks them, and persists JSONL. Loaded chunks feed both embedding/vector search and the BM25 index. Vector and BM25 ranked results feed RRF for hybrid results. Evaluation compares retrieved parent document IDs for judged queries against qrels.

## Project structure

```text
.
├── data/
│   ├── processed/
│   │   ├── chunks.jsonl
│   │   └── embeddings.npy
│   └── raw/
│       ├── corpus/corpus-00000-of-00001.parquet
│       ├── queries/queries-00000-of-00001.parquet
│       └── qrels/test.tsv
├── src/
│   ├── embeddings/
│   │   ├── embedding_model.py
│   │   └── embedding_store.py
│   ├── evaluation/
│   │   ├── evaluate_retrieval.py
│   │   ├── failure_analysis.py
│   │   ├── inspect_qrels.py
│   │   └── metrics.py
│   ├── ingestion/
│   │   ├── chunker.py
│   │   ├── document_loader.py
│   │   ├── inspect_dataset.py
│   │   └── storage.py
│   ├── retrieval/
│   │   ├── bm25_search.py
│   │   ├── hybrid_search.py
│   │   └── vector_search.py
│   ├── main.py
│   ├── search_runners/
│   │   ├── run_bm25_search.py
│   │   ├── run_hybrid_search.py
│   │   └── run_vector_search.py
├── tests/
│   ├── temporary.py
│   ├── test_chunks.py
│   ├── test_embeddings.py
│   │   └── executable experiment; no pytest test functions
│   ├── test_metrics.py
│   └── test_vector_search.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Running the project

Run from the repository root. Ingestion creates/replaces the processed chunk JSONL file; the search and evaluation runners expect that file to exist. Vector and hybrid search also expect the embedding file, which the vector runner creates on its first run.

```bash
# Inspect raw dataset structure and counts
python -m src.ingestion.inspect_dataset

# Ingest, validate, chunk, persist, and reload corpus passages
python -m src.main

# Generate embeddings if missing, then run a vector search
python -m src.search_runners.run_vector_search

# Build and run BM25 search
python -m src.search_runners.run_bm25_search

# Run vector + BM25 fusion
python -m src.search_runners.run_hybrid_search

# Inspect one judged query and its relevant documents
python -m src.evaluation.inspect_qrels

# Evaluate Recall@5 and Recall@10
python -m src.evaluation.evaluate_retrieval

# Run pytest-discovered tests
python -m pytest
```

`pytest.ini` sets `pythonpath = .` and `testpaths = tests`. The chunk tests read the persisted artifact and therefore require ingestion output. `tests/test_embeddings.py` is named like a test module but contains top-level executable code and no `test_*` functions; pytest may import and execute it during discovery, including loading the embedding model. It is an experiment that prints vector shapes and norms, not an assertion-based embedding test. `tests/temporary.py` has no pytest test functions.

## What the tests validate

- `tests/test_chunks.py`: the persisted file has 10,302 records, chunk IDs are unique, each record has required fields, and text is non-empty.
- `tests/test_vector_search.py`: manual cosine similarity for same-direction, perpendicular, opposite, and zero vectors.
- `tests/test_metrics.py`: Recall@K calculation and the empty-relevance behavior.
- `tests/test_embeddings.py`: a top-level experiment that generates embeddings and prints their shape and pre/post manually normalized L2 norms; it does not assert behavior.

There are no integration tests covering the complete ingestion-to-retrieval pipeline, BM25 ranking, RRF ranking, or end-to-end evaluation.

## Python concepts used

| Concept | Explanation |
| --- | --- |
| Pandas DataFrame | Table-like data structure; comparable to a database result set. `pd.read_parquet()` loads a Parquet table. |
| Dictionaries and lists | Key/value records and ordered collections, similar to Java `Map<String, Object>` and `ArrayList`. |
| Sets | Collections of unique values, similar to Java `HashSet`; used for duplicate IDs and relevant-document comparisons. |
| `pathlib.Path` | Object-oriented filesystem paths with operations such as `open()` and `mkdir()`. |
| JSON and JSONL | JSON serializes records; JSONL stores one JSON record per line for line-oriented processing. |
| NumPy arrays | Dense numeric matrices and vector operations used for embeddings and dot-product ranking. |
| Pytest assertions | Assertions fail a test when an expected condition is false; `pytest.approx` handles floating-point comparisons. |

## Interview preparation

Answers start with an intuitive explanation, then add the technical detail. Java comparisons are included where useful.

### 1. Why do we need document ingestion?

**Simple:** Search needs source data in a consistent form. Ingestion reads and prepares those records for indexing.

**Technical:** It is the boundary between raw source formats and downstream indexing: records are loaded, normalized, validated, assigned identifiers, and enriched with metadata. Here, a Parquet row becomes a dictionary with `document_id`, title, text, and source metadata.

### 2. Why do we clean documents?

**Simple:** Invalid records and inconsistent whitespace make data harder to split, inspect, and search.

**Technical:** Normalization makes stored text and chunking more predictable. Filtering empty IDs/text and duplicate IDs avoids invalid or ambiguous records. Null/schema validation could be stronger because source fields are converted to strings.

### 3. What is document chunking?

**Simple:** Chunking divides a long document into smaller passages that can be retrieved independently.

**Technical:** Passage-level indexing can return a focused part of a long source. This implementation applies recursive character splitting and carries parent IDs and metadata into each chunk.

### 4. Fixed-size vs. recursive chunking?

**Simple:** Fixed-size chunking cuts at an interval; recursive chunking tries preferred boundaries such as paragraphs and line breaks first.

**Technical:** The splitter follows an ordered separator list, falling back to finer separators to meet the size constraint. It uses character length rather than token count; `". "` is a literal sentence-like separator.

### 5. What is chunk overlap?

**Simple:** A small region is repeated in adjacent chunks to preserve context near a boundary.

**Technical:** Overlap can keep related ideas together for retrieval, at the cost of repeated text and a larger index. This project uses 150 characters.

### 6. Why use document IDs and chunk IDs?

**Simple:** A chunk ID identifies a passage; its document ID points back to the original article.

**Technical:** Chunk IDs distinguish passages from one source, while parent IDs support attribution, grouping, deduplication, and evaluation joins. This resembles a child row carrying a foreign key to its parent record.

### 7. Why JSONL instead of a JSON array?

**Simple:** Each line is a standalone record that can be inspected and read independently.

**Technical:** Line-oriented processing avoids a single enclosing array and supports streaming patterns. This loader nevertheless collects all records in memory.

### 8. Why preserve metadata?

**Simple:** Metadata records where a passage came from and helps identify its source.

**Technical:** Provenance and attributes can be displayed, filtered, audited, or joined without mixing them into passage text. Chunks retain title, document ID, and `source: scifact` metadata.

### 9. What are embeddings?

**Simple:** An embedding is a list of numbers that represents the meaning of text.

**Technical:** An encoder maps text into a dense vector space in which semantic relationships are represented by geometric proximity. Similar wording is not required for semantically related text to be close.

### 10. Why use Sentence Transformers?

**Simple:** It provides a ready-to-use model that converts sentences or passages into vectors suited to similarity search.

**Technical:** Sentence Transformers wraps transformer encoders and a convenient batching/encoding API. This project loads `sentence-transformers/all-MiniLM-L6-v2` locally and encodes corpus chunks and queries.

### 11. What does embedding dimension 384 mean?

**Simple:** Each piece of text is represented by 384 numeric values.

**Technical:** The model output for one text is a 384-element vector, and the corpus matrix has one row per chunk and 384 columns. These coordinates are learned features, not 384 human-readable labels.

### 12. What is cosine similarity?

**Simple:** It measures how similar two vectors point in direction.

**Technical:** Cosine similarity is the dot product divided by the product of vector magnitudes. It is invariant to vector magnitude, and the implementation rejects a zero-vector denominator.

### 13. Why normalize embeddings?

**Simple:** Normalization gives each nonzero vector length one, so comparison focuses on direction.

**Technical:** For unit L2 vectors, cosine similarity equals dot product. This makes all corpus similarities computable efficiently with one NumPy matrix-vector dot product. The search paths request normalized embeddings from the model.

### 14. Vector search vs. keyword search?

**Simple:** Vector search can match related meanings; keyword search rewards matching words.

**Technical:** Dense retrieval ranks embedding similarity; lexical retrieval such as BM25 scores token overlap with term and collection statistics. Dense retrieval may capture paraphrases while lexical retrieval can be strong for exact terms, names, and identifiers.

### 15. How does BM25 work conceptually?

**Simple:** BM25 gives stronger scores when query words occur in a passage, while accounting for how common each word is and how long the passage is.

**Technical:** BM25 is a probabilistic lexical ranking function with term-frequency saturation, inverse document-frequency weighting, and document-length normalization. This implementation uses BM25Okapi from `rank-bm25` over tokenized chunks.

### 16. What is vocabulary mismatch?

**Simple:** It happens when a query and a relevant passage use different words for the same idea.

**Technical:** Exact lexical overlap can be low for synonyms, paraphrases, spelling variants, or domain-specific alternatives. A vector retriever can help when semantic similarity bridges the wording difference.

### 17. What is hybrid retrieval?

**Simple:** It combines results from more than one retrieval method—in this project, vector and BM25 search.

**Technical:** A fusion stage combines independent rankings so dense semantic matching and lexical matching both contribute to candidate ordering.

### 18. What is Reciprocal Rank Fusion?

**Simple:** Each result earns a contribution based on its position in each ranked list; results ranked highly by multiple methods tend to rise.

**Technical:** RRF sums `1 / (k + rank)` over lists where a result appears. Here, `k` is 60 and ranks start at 1. This implementation fuses chunk IDs and optionally deduplicates parent documents afterward.

### 19. Why use rank fusion instead of adding raw scores?

**Simple:** Different search methods produce scores on different scales, so adding those scores directly can give one method too much influence.

**Technical:** Vector similarities and BM25 scores are not calibrated to a shared range. RRF uses ordinal rank positions, avoiding a direct comparison between incompatible score magnitudes.

### 20. Why deduplicate by document ID?

**Simple:** Several high-ranked chunks can come from the same article; deduplication gives the user a broader set of source documents.

**Technical:** Parent-document deduplication is a result-list policy that keeps the first/highest-ranked chunk per document. It changes which document candidates occupy top K, so its timing must be consistent when comparing retrieval methods.

### 21. What are Corpus, Queries, and Qrels?

**Simple:** The corpus is what search can find, queries are what it searches for, and qrels record known relevant documents for queries.

**Technical:** Qrels map `query-id` to `corpus-id` with a relevance score. The evaluator converts query and corpus IDs to strings because their source types differ, then matches only query IDs present in qrels.

### 22. What is Recall@K?

**Simple:** It asks what fraction of a query’s known relevant documents appeared in the first K results.

**Technical:** Recall@K is the count of relevant retrieved documents among the top K divided by the total number of relevant documents for that query. Evaluation reports the average across judged queries.

### 23. Why is unjudged not the same as irrelevant?

**Simple:** A document or query without a judgment has unknown relevance; it has not necessarily been judged irrelevant.

**Technical:** Incomplete qrels contain explicit judgments only for some query-document pairs. Treating absent queries as having zero relevant documents incorrectly turns missing labels into negative labels. This evaluator limits its query set to judged query IDs.

### 24. Why map chunks to parent documents?

**Simple:** Qrels identify whole corpus documents, but retrieval returns passages, so the result IDs must be translated to the same level as the labels.

**Technical:** Each result’s `document_id` is compared with qrels `corpus-id`; otherwise chunk IDs cannot join to document-level relevance judgments. Multiple chunks from one source must also be handled according to a document-ranking policy.

### 25. What is evaluation fairness here?

**Simple:** Methods should be compared with the same rules for producing the evaluated top-K documents.

**Technical:** Vector and BM25 currently select K chunks before parent-document deduplication; hybrid deduplicates during fusion and then truncates to K documents. This changes candidate counts and ranking conditions. The baseline figures are therefore preliminary until all methods use a consistent document-level policy and scores are recalculated.

### 26. What are the limitations of Recall@K?

**Simple:** Recall shows whether relevant documents were found, but not whether the top results are precise or ordered well, nor whether an answer is correct.

**Technical:** Recall ignores non-relevant results except through the fixed cutoff and does not distinguish rank positions within the top K. It also depends on qrels coverage and relevance definitions. Precision@K, MRR, and answer-level evaluation can provide complementary views; these are pending work here.

### 27. What tests exist?

**Simple:** There are checks for chunk artifacts, cosine similarity, and Recall@K; the embedding file is an experiment rather than an assertion-based test.

**Technical:** `test_chunks.py` validates persisted chunk count and fields, `test_vector_search.py` validates cosine cases, and `test_metrics.py` checks Recall behavior. There are no complete pipeline integration tests. `test_embeddings.py` executes at module import and prints shape/norms without pytest test functions.

## Known limitations and next steps

These items remain pending:

- Make document-level ranking and deduplication consistent across Vector, BM25, and Hybrid evaluation.
- Recalculate fair Recall@5 and Recall@10 results after correcting the evaluation policy.
- Implement Precision@K and MRR.
- Complete failure analysis in `src/evaluation/failure_analysis.py`.
- Investigate poor retrieval queries and ranking errors.
- Explore retrieval improvements after establishing a fair baseline.
- Strengthen null and schema validation for source documents.

The current baseline table should not be presented as the final comparative benchmark until the ranking fairness issue is resolved and the scores have been recalculated.

## Phase 2 – Roadmap

Phase 2 extends the current retrieval system toward an evaluated, grounded RAG application. The stages below are planned work; they are not claims about features already implemented.

### Step 6 – Strengthen retrieval evaluation

- Fix document-level ranking consistency across Vector, BM25, and Hybrid evaluation.
- Recalculate fair Recall@5 and Recall@10 results.
- Implement Precision@K and MRR.
- Perform retrieval failure analysis and investigate poor queries and ranking errors.

### Step 7 – Build the RAG generation pipeline

- Process user queries through hybrid retrieval.
- Retrieve and assemble context from ranked passages.
- Construct prompts and integrate an LLM.
- Generate answers grounded in retrieved documents.
- Attribute sources and provide citations.

### Step 8 – Context engineering

- Select and order context passages.
- Manage the available token budget.
- Handle duplicate and irrelevant chunks.
- Apply context compression where appropriate.

### Step 9 – RAG evaluation

- Evaluate faithfulness and answer relevancy.
- Evaluate context precision and context recall.
- Compare generated answers with their source documents.

### Step 10 – Production engineering

- Integrate the pipeline with FastAPI and define request/response schemas.
- Support streaming responses.
- Add logging, observability, and error handling.
- Optimize performance.

### Step 11 – Advanced RAG

- Explore query rewriting and query expansion.
- Add Cross-Encoder reranking.
- Add metadata filtering and multi-query retrieval.
- Optimize retrieval based on evaluation results.
