# RETRIEVA -- Semantic & Hybrid Search Engine

RETRIEVA is a learning and portfolio project that builds a search system
for scientific documents and extends it toward a Retrieval-Augmented
Generation (RAG) application. It ingests and chunks the BEIR SciFact
corpus, supports dense vector retrieval and BM25 lexical retrieval,
combines ranked results with Reciprocal Rank Fusion (RRF), and evaluates
retrieval against relevance judgments (qrels).

The retrieval baseline now includes consistent document-level ranking
across Vector, BM25, and Hybrid methods, with Recall@K, Precision@K, and
MRR@K metrics. Retrieval failure analysis has also been run to identify
queries where all retrieval methods failed.

## Project progress

  -----------------------------------------------------------------------
  Step                    Status                  Scope
  ----------------------- ----------------------- -----------------------
  Step 1: ingestion and   Implemented             Inspect and load
  preprocessing                                   SciFact data, validate
                                                  and normalize
                                                  documents, chunk,
                                                  persist as JSONL, and
                                                  reload chunks.

  Step 2: embeddings and  Implemented             Generate and persist
  vector search                                   normalized
                                                  384-dimensional
                                                  embeddings, reuse
                                                  stored embeddings, and
                                                  retrieve ranked chunks
                                                  by vector similarity.

  Step 3: BM25 keyword    Implemented             Tokenize chunk text and
  retrieval                                       rank chunks with
                                                  BM25Okapi.

  Step 4: hybrid          Implemented             Fuse vector and BM25
  retrieval                                       rankings with RRF, with
                                                  optional
                                                  parent-document
                                                  deduplication.

  Step 5: retrieval       Implemented             Evaluate judged queries
  evaluation                                      with consistent
                                                  document-level ranking
                                                  using Recall@K,
                                                  Precision@K, and MRR@K.

  Step 6: retrieval       Initial analysis        Identify queries where
  failure analysis        implemented             all methods fail,
                                                  inspect qrels
                                                  documents, and prepare
                                                  a separate manual
                                                  relevance-audit
                                                  dataset. Full manual
                                                  validation is not
                                                  complete.

  Step 7: RAG generation  Planned / next          Retrieve context,
  pipeline                                        construct prompts,
                                                  integrate an LLM,
                                                  generate grounded
                                                  answers, and cite
                                                  sources.
  -----------------------------------------------------------------------

## Technology and installation

The project uses Python, Pandas and PyArrow for Parquet data, NumPy,
LangChain Text Splitters, Sentence Transformers, `rank-bm25` /
BM25Okapi, and pytest.

Install the declared package and the project dependencies with:

``` bash
python -m pip install -r requirements.txt pandas pyarrow numpy langchain-text-splitters sentence-transformers rank-bm25 pytest
```

Run commands from the repository root. The embedding model is loaded
locally through Sentence Transformers. The first run may download the
model.

## Dataset

The local dataset is BEIR SciFact:

  ---------------------------------------------------------------------------------------------------
  Data                    Path                                                Meaning
  ----------------------- --------------------------------------------------- -----------------------
  Corpus                  `data/raw/corpus/corpus-00000-of-00001.parquet`     Searchable documents
                                                                              with `_id`, title, and
                                                                              text.

  Queries                 `data/raw/queries/queries-00000-of-00001.parquet`   Query IDs and query
                                                                              text.

  Qrels                   `data/raw/qrels/test.tsv`                           Judgments linking query
                                                                              IDs to corpus document
                                                                              IDs and relevance
                                                                              scores.
  ---------------------------------------------------------------------------------------------------

Dataset figures:

-   **5,183 corpus documents**
-   **1,109 queries**
-   **339 qrels rows / relevance judgments**
-   **300 unique judged query IDs**
-   **10,302 generated chunks**

The corpus contains the documents to search. Queries are the search
inputs. Qrels (query relevance judgments) identify known relevant corpus
documents for a query. Qrels use `query-id`, `corpus-id`, and `score`
columns.

Only queries with relevance judgments are included in retrieval
evaluation. Queries absent from qrels are unjudged, not
known-irrelevant.

## Implemented steps

### Step 1 -- Data ingestion and preprocessing

`src/ingestion/inspect_dataset.py` inspects the corpus and query Parquet
files and qrels TSV. It prints sample rows, columns, counts, corpus
word-count statistics, and the longest documents.

`src/ingestion/document_loader.py` loads corpus records from Parquet and
builds records with `document_id`, `title`, `text`, and `metadata`.
Validation removes records with empty IDs or text and duplicate document
IDs. Whitespace runs in titles and text are collapsed to a single space.

`src/ingestion/chunker.py` uses `RecursiveCharacterTextSplitter` with a
**1,000-character chunk size** and **150-character overlap**. It tries
paragraph breaks, line breaks, sentence-like separators, spaces, and
then individual characters. Each chunk has a zero-based ID of the form
`<document_id>_chunk_<index>` and retains its parent `document_id`,
title, and metadata.

`src/ingestion/storage.py` writes chunks as UTF-8 JSON Lines to
`data/processed/chunks.jsonl` and reads them back. `src/main.py` runs
loading, validation, chunking, persistence, and reloads a sample to
verify persistence.

### Step 2 -- Embeddings and vector search

`src/embeddings/embedding_model.py` loads
`sentence-transformers/all-MiniLM-L6-v2`. This local Sentence
Transformers model produces **384-dimensional** dense embeddings.

The vector-search pipeline encodes chunk text with
`normalize_embeddings=True` and saves the matrix as
`data/processed/embeddings.npy`. If the file exists, it is loaded rather
than regenerated. The expected matrix shape is
`(number_of_chunks, 384)`.

`src/retrieval/vector_search.py` ranks chunks using NumPy dot product.
Since the corpus and query embeddings are L2-normalized, dot product is
equivalent to cosine similarity. Results retain both `chunk_id` and
parent `document_id`, so passages can be traced to their source
documents.

### Step 3 -- BM25 keyword retrieval

`src/retrieval/bm25_search.py` tokenizes text using lowercase conversion
and the regular expression `\b\w+\b`, builds a `BM25Okapi` index over
chunk text, and returns ranked chunks with their IDs, text, and scores.

BM25 is a lexical retrieval method. It scores query terms using term
frequency, inverse document frequency, and document-length
normalization. It can perform well when query and document wording
overlaps, but may miss relevant passages when they use different terms
or synonyms.

### Step 4 -- Hybrid retrieval with Reciprocal Rank Fusion

`src/retrieval/hybrid_search.py` combines Vector and BM25 ranked lists
using Reciprocal Rank Fusion.

``` text
RRF_score(d) = Σ 1 / (k + rank(d))
```

The configured RRF constant is **k = 60**, and ranks begin at 1. RRF
uses rank positions instead of adding raw vector and BM25 scores, which
are on different scales.

The implementation fuses results by `chunk_id` and accumulates
contributions for chunks appearing in multiple result lists.
Parent-document deduplication is applied as a separate
ranking/result-list policy; it does not change the RRF formula.

### Step 5 -- Retrieval evaluation

`src/evaluation/evaluate_retrieval.py` reads qrels and query Parquet
data. Query IDs are normalized to strings before joining because the
qrels TSV and query Parquet data use different source types.

Retrieval returns chunks, while qrels identify corpus documents.
Therefore, each retrieved chunk is mapped to its parent `document_id`
before comparison with qrels.

#### Document-level ranking policy

For a fair comparison, all three retrieval methods use the same
evaluation policy:

1.  Retrieve the full candidate ranking from each retrieval method.
2.  For Hybrid, fuse the Vector and BM25 candidate rankings using RRF.
3.  Deduplicate chunks by parent `document_id`, retaining the
    highest-scoring chunk for each document.
4.  Rank the unique documents by the corresponding method score.
5.  Calculate metrics at the same document-level cutoff.

For Vector and BM25, the chunk similarity or BM25 score is used when
retaining the best chunk. For Hybrid, the RRF score is used.

This is a max-chunk-score document aggregation policy. Other aggregation
policies are possible, but a consistent policy is essential when
comparing methods.

#### Metrics implemented

**Recall@K**

``` text
Recall@K = Relevant documents retrieved in top K / Total relevant documents
```

Recall measures the fraction of known relevant documents retrieved
within the first K results.

**Precision@K**

``` text
Precision@K = Relevant documents retrieved in top K / K
```

Precision measures the fraction of the first K results that are
relevant.

**MRR@K (Mean Reciprocal Rank)**

For each query, reciprocal rank is `1 / rank` of the first relevant
result within K. If no relevant result appears within K, the reciprocal
rank is zero. MRR@K is the mean reciprocal rank across evaluated
queries.

The reported metrics are macro averages: calculate the metric per judged
query, then average across the evaluated queries.

#### Corrected evaluation results

The following results use the consistent document-level ranking policy
described above.

  -------------------------------------------------------------------------------------
  Retrieval     Recall@5   Precision@5      MRR@5   Recall@10   Precision@10     MRR@10
  method                                                                     
  ----------- ---------- ------------- ---------- ----------- -------------- ----------
  Vector          0.7357        0.1613     0.5948      0.7973         0.0903     0.6022

  BM25            0.6964        0.1493     0.5913      0.7465         0.0813     0.5991

  Hybrid          0.7337        0.1600     0.6360      0.7907         0.0887     0.6425
  -------------------------------------------------------------------------------------

#### Initial interpretation

-   **Vector** has the highest Recall@5, Recall@10, Precision@5, and
    Precision@10 in this run.
-   **Hybrid** has the highest MRR@5 and MRR@10, meaning its first
    relevant result tends to appear earlier in the ranked list.
-   **BM25** trails the other methods on these reported metrics in the
    current configuration.
-   There is no universal winner. Results depend on the dataset,
    chunking, embedding model, retrieval configuration, and document
    aggregation policy.
-   Precision@10 is lower than Precision@5 because the denominator
    increases from 5 to 10 while the number of relevant documents per
    query is small.

These are project baseline results, not universal performance claims.

### Step 6 -- Retrieval failure analysis

The project includes retrieval failure analysis to investigate queries
for which Vector, BM25, and Hybrid all fail to retrieve any
qrels-relevant document in the evaluated top results.

The analysis produced a report containing **35 complete-failure query
cases**. For each case, the report records the query, qrels-relevant
document details, and the top retrieved document IDs from the retrieval
methods.

A separate manual audit dataset was also prepared at:

``` text
reports/manual_relevance_audit.csv
```

It contains **15 audit rows for 14 candidate query IDs**. One query has
two qrels-relevant documents, which is why the row count is higher than
the number of query IDs.

The audit is intended to distinguish between:

-   **Ground-truth mismatch:** the qrels-labelled document does not
    appear relevant to the query.
-   **Retrieval failure:** the qrels judgement appears valid, but the
    retrieval methods fail to rank a relevant document.
-   **Uncertain / requires further review:** the available evidence is
    insufficient to make a confident classification.

One case has been manually confirmed as an incorrect relevance
judgement: query ID `13`. Its claim concerns perinatal mortality and low
birth weight, while its qrels document concerns childhood underweight
prevalence and does not support the claim.

The remaining suspected mismatches have **not** been individually
validated. The audit is therefore incomplete and must not be presented
as a fully verified relabelling of SciFact qrels.

**Important:** Original BEIR qrels are preserved. Manual audit decisions
are kept separately; do not silently modify the source qrels or treat
unreviewed cases as confirmed mismatches. Also, a qrels mismatch does
not prove that every unjudged retrieved document is relevant.

## Architecture and data flow

``` mermaid
flowchart TD
    A[SciFact Dataset] --> B[Dataset Inspection]
    B --> C[Document Loading]
    C --> D[Validation and Normalization]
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
    N[Queries] --> O[Retrieval Evaluation]
    P[Qrels] --> O
    M --> O
    I --> O
    K --> O
    O --> Q[Recall / Precision / MRR]
    O --> R[Failure Analysis]
```

## Project structure

``` text
Retrieva/
├── data/
│   ├── processed/
│   │   ├── chunks.jsonl
│   │   └── embeddings.npy
│   └── raw/
│       ├── corpus/corpus-00000-of-00001.parquet
│       ├── queries/queries-00000-of-00001.parquet
│       └── qrels/test.tsv
├── reports/
│   ├── complete_failure_audit.md
│   └── manual_relevance_audit.csv
├── src/
│   ├── embeddings/
│   │   ├── embedding_model.py
│   │   └── embedding_store.py
│   ├── evaluation/
│   │   ├── evaluate_retrieval.py
│   │   ├── failure_analysis.py
│   │   ├── metrics.py
│   │   ├── inspect_qrels.py
│   │   └── create_manual_audit.py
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
│   ├── run_bm25_search.py
│   ├── run_hybrid_search.py
│   └── run_vector_search.py
├── tests/
│   ├── test_chunks.py
│   ├── test_embeddings.py
│   ├── test_metrics.py
│   └── test_vector_search.py
├── pytest.ini
├── requirements.txt
└── README.md
```

The structure above lists the main project files and report artifacts
discussed during development. If your local repository has additional
files or different names, keep the actual repository tree as the source
of truth.

## Running the project

Run commands from the repository root.

``` bash
# Inspect raw dataset structure and counts
python -m src.ingestion.inspect_dataset

# Ingest, validate, chunk, persist, and reload corpus passages
python -m src.main

# Generate embeddings if missing, then run a vector search
python -m src.run_vector_search

# Build and run BM25 search
python -m src.run_bm25_search

# Run Vector + BM25 fusion
python -m src.run_hybrid_search

# Inspect one judged query and its relevant documents
python -m src.evaluation.inspect_qrels

# Evaluate Recall, Precision, and MRR
python -m src.evaluation.evaluate_retrieval

# Run tests
python -m pytest
```

`pytest.ini` configures the project root on the Python path and sets
`tests` as the test directory. Some tests depend on processed artifacts
being present.

## Python concepts used

  -----------------------------------------------------------------------
  Concept                             Explanation
  ----------------------------------- -----------------------------------
  Pandas DataFrame                    Table-like data structure;
                                      comparable to a database result
                                      set.

  Dictionaries and lists              Key/value records and ordered
                                      collections, similar to Java `Map`
                                      and `ArrayList`.

  Sets                                Collections of unique values,
                                      similar to Java `HashSet`.

  `pathlib.Path`                      Object-oriented filesystem paths
                                      and file operations.

  JSON and JSONL                      JSON serializes records; JSONL
                                      stores one JSON record per line.

  NumPy arrays                        Dense numeric matrices and vector
                                      operations used for embeddings and
                                      ranking.

  Pytest assertions                   Assertions fail a test when an
                                      expected condition is false;
                                      `pytest.approx` handles
                                      floating-point comparisons.

  List comprehensions                 Concise syntax for building a list
                                      from an iterable, similar to
                                      mapping a collection in Java.

  Type hints                          Optional type annotations that
                                      document expected parameter and
                                      return types.
  -----------------------------------------------------------------------

## Interview preparation

The project provides hands-on examples for explaining the following
topics in interviews:

1.  Document ingestion, validation, and normalization.
2.  Fixed-size versus recursive chunking and the effect of overlap.
3.  Chunk IDs, parent document IDs, and metadata preservation.
4.  Embeddings, vector dimensions, and semantic similarity.
5.  Cosine similarity, L2 normalization, and dot-product search.
6.  Dense vector retrieval versus lexical retrieval.
7.  BM25, term frequency, inverse document frequency, and length
    normalization.
8.  Vocabulary mismatch and semantic retrieval.
9.  Hybrid retrieval and Reciprocal Rank Fusion.
10. Why rank fusion is useful when raw retrieval scores are not directly
    comparable.
11. Qrels, judged queries, incomplete relevance labels, and evaluation
    boundaries.
12. Recall@K, Precision@K, MRR@K, and macro averaging.
13. Mapping chunk-level results to document-level relevance labels.
14. Consistent document aggregation and fair retrieval comparisons.
15. Failure analysis, relevance-label quality, and the difference
    between retrieval errors and ground-truth errors.

## Known limitations

-   The SciFact qrels are incomplete; an unjudged document must not
    automatically be treated as irrelevant.
-   The manual relevance audit is incomplete. Only query ID `13` has
    been confirmed as a qrels mismatch so far.
-   Current document-level evaluation uses the highest-scoring chunk per
    parent document. Other aggregation strategies may produce different
    rankings.
-   Full-candidate retrieval is useful for an exhaustive baseline but
    can become expensive as the corpus grows.
-   The local dataset and evaluation set are relatively small; results
    should not be generalized to all domains.
-   Source-document null and schema validation can be strengthened.
-   More integration tests are needed for BM25, RRF, and the end-to-end
    evaluation pipeline.
-   Retrieval metrics evaluate retrieval ranking, not the factual
    correctness or faithfulness of an LLM-generated answer.

## Phase 2 -- Roadmap

The following stages are planned work. They are not claims that the
features are already implemented.

### Step 7 -- Build the RAG generation pipeline (next)

-   Accept a user query.
-   Run hybrid retrieval to find relevant passages.
-   Select and assemble context from the ranked passages.
-   Construct a prompt with clear instructions and source context.
-   Integrate an LLM and generate an answer grounded in retrieved
    documents.
-   Return source references/citations with the answer.
-   Handle cases where retrieval does not provide sufficient evidence.

### Step 8 -- Context engineering

-   Select and order context passages.
-   Manage the available token budget.
-   Handle duplicate and irrelevant chunks.
-   Explore context compression where appropriate.
-   Preserve source attribution through context assembly.

### Step 9 -- RAG evaluation

-   Evaluate faithfulness and answer relevancy.
-   Evaluate context precision and context recall.
-   Compare generated answers with their source documents.
-   Inspect hallucinations and unsupported claims.

### Step 10 -- Production engineering

-   Integrate the pipeline with FastAPI and define request/response
    schemas.
-   Support streaming responses.
-   Add logging, observability, and error handling.
-   Optimize latency, throughput, and resource usage.

### Step 11 -- Advanced RAG

-   Explore query rewriting and query expansion.
-   Add Cross-Encoder reranking.
-   Add metadata filtering and multi-query retrieval.
-   Compare retrieval and RAG quality using evaluation results.
