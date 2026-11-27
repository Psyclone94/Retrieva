# RETRIEVA – Semantic & Hybrid Search Engine

RETRIEVA is a learning project for building a search system that can find relevant scientific documents from natural language queries. The long-term objective is to compare and combine three retrieval approaches: vector search (semantic similarity), BM25 keyword search, and hybrid retrieval (a combination of semantic and lexical results).

At present, the implemented pipeline prepares and persists SciFact documents as text chunks. The retrieval approaches are future work; having files with retrieval-related names in the repository does not mean those approaches are implemented.

## Current project progress

| Step | Status | Scope |
| --- | --- | --- |
| Step 1: ingestion, processing, chunking, persistence, and validation | Completed | Inspect the dataset, load and clean documents, create chunks, persist them as JSONL, and validate the saved records. |
| Step 2: retrieval and search evaluation | Not started | Vector embeddings and search, BM25, hybrid retrieval, and retrieval evaluation. |

## Technology stack

| Technology | Use in this project |
| --- | --- |
| Python | Implements the ingestion and data processing pipeline. |
| Pandas | Reads Parquet files and iterates through corpus records. |
| PyArrow | A Pandas Parquet engine needed to read the supplied Parquet data. |
| LangChain Text Splitters | Provides `RecursiveCharacterTextSplitter` for character-based chunking. |
| JSON / JSONL | JSON represents each chunk; JSON Lines stores one JSON record per line in `data/processed/chunks.jsonl`. |
| Pytest | Checks the persisted chunk count, uniqueness of chunk IDs, required fields, and non-empty text. |
| Hugging Face BEIR SciFact | Scientific claim verification dataset used as the corpus, queries, and relevance data. |

`requirements.txt` is currently empty. The code imports Pandas and `langchain_text_splitters`; reading Parquet also requires a Parquet engine such as PyArrow. The project uses pytest for its tests. Install the current runtime and test dependencies with:

```bash
python -m pip install pandas pyarrow langchain-text-splitters pytest
```

## Dataset information

The local data is the BEIR SciFact dataset. The supplied dataset is described as containing 5,183 corpus documents, 1,109 queries, and 339 relevance judgments. Corpus and query data are stored in Parquet files; the test qrels are stored as a tab-separated TSV file.

| Data | Local file | Meaning |
| --- | --- | --- |
| Corpus | `data/raw/corpus/corpus-00000-of-00001.parquet` | The documents a search system can retrieve. Each record includes an identifier (`_id`), title, and text. |
| Queries | `data/raw/queries/queries-00000-of-00001.parquet` | Search questions or claims that a retrieval system receives. |
| Qrels | `data/raw/qrels/test.tsv` | Query relevance judgments: which corpus document IDs are relevant to each query, and their relevance labels. |

In a retrieval evaluation, a system runs each query against the corpus and returns ranked documents. Its results are compared with qrels to measure whether relevant documents appear near the top. The current code inspects all three data sources, but it does not yet run retrieval or compute evaluation metrics.

## Step 1: implementation details

### 1. Dataset inspection

`src/ingestion/inspect_dataset.py` reads the corpus and queries with `pandas.read_parquet()` and qrels with `pandas.read_csv(..., sep="\t")`. It prints sample rows, columns, and record counts. It also computes corpus word counts and prints descriptive statistics and the five longest documents. This is an inspection script; it does not modify the source dataset.

### 2. Document loading

`src/ingestion/document_loader.py` reads the corpus Parquet file into a Pandas DataFrame, iterates over its rows with `iterrows()`, and builds a Python dictionary for each document with `document_id`, `title`, `text`, and `metadata`. The metadata currently records `source: scifact`.

### 3. Validation and whitespace cleaning

`validate_documents()` skips records with an empty document ID or text and drops duplicate document IDs using a set. It normalizes whitespace in title and text with `" ".join(value.split())`: runs of whitespace become one space, and leading and trailing whitespace disappear. The loader converts values to strings before this validation; robust handling of null values is a future improvement.

### 4. Recursive document chunking

`src/ingestion/chunker.py` uses `RecursiveCharacterTextSplitter` with a chunk size of **1,000 characters** and an overlap of **150 characters**. It tries these separators in order:

```python
["\n\n", "\n", ". ", " ", ""]
```

This means it first tries to split at paragraph boundaries, then line breaks, sentence-like `". "` boundaries, spaces, and finally individual characters when needed to satisfy the size limit. Chunking makes long documents small enough to process and retrieve as focused passages. Overlap carries some surrounding context across adjacent chunks, reducing the chance that a useful sentence or idea is split away from its context.

### 5. Chunk and document IDs

Each chunk preserves its parent `document_id` and gets an ID in the form `<document_id>_chunk_<zero-based-index>`. These IDs identify a chunk uniquely within a document and make it possible to trace a retrieved passage back to its source document.

### 6. Chunk persistence and loading

`src/ingestion/storage.py` creates the output directory if needed, then writes each chunk as one JSON object per line to `data/processed/chunks.jsonl`. It uses UTF-8 and `ensure_ascii=False`, preserving readable non-ASCII text. `load_chunks()` reads the file line by line and deserializes each line with `json.loads()`.

JSONL is convenient for record-oriented processing: records can be read one at a time, and adding or inspecting a record does not require parsing a single enclosing JSON array. The current writer opens the output in write mode, so each run replaces the previous output file.

### 7. Pipeline and validation

`src/main.py` runs loading, validation, chunking, saving, and reloading in that order. It prints the generated and loaded chunk counts and the first loaded record as a persistence check. The checked-in output contains **10,302 chunks**, and `tests/test_chunks.py` asserts that count. The tests also verify that chunk IDs are unique, every record has the required fields, and no chunk has empty text.

The dataset figures above (5,183 documents, 1,109 queries, 339 qrels) are the supplied project figures. They were not re-counted in this environment because Pandas is not installed. The source code and test confirm the configured chunking behavior and expected chunk count, but there is no automated test here for source dataset counts or cleaning behavior.

## Architecture and data flow

```mermaid
flowchart LR
    A[SciFact Dataset] --> B[Dataset Inspection]
    B --> C[Document Loader]
    C --> D[Document Validation]
    D --> E[Recursive Chunking]
    E --> F[JSONL Persistence]
    F --> G[Chunk Loading]
    G --> H[Pytest Validation]
```

## Project folder structure

```text
.
├── data/
│   ├── processed/
│   │   └── chunks.jsonl
│   └── raw/
│       ├── corpus/
│       │   └── corpus-00000-of-00001.parquet
│       ├── queries/
│       │   └── queries-00000-of-00001.parquet
│       └── qrels/
│           └── test.tsv
├── src/
│   ├── embeddings/
│   │   └── embedding_model.py
│   ├── evaluation/
│   │   ├── failure_analysis.py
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
│   └── main.py
├── tests/
│   └── test_chunks.py
├── README.md
└── requirements.txt
```

The `embeddings`, `retrieval`, and `evaluation` modules are present in the tree, but Step 1's executable pipeline does not use them. Their presence alone is not evidence that embeddings, search, or metrics are implemented.

## How to run

Run these commands from the repository root. The relative paths in the code expect that working directory.

```bash
# Install runtime and test dependencies (requirements.txt is currently empty)
python -m pip install pandas pyarrow langchain-text-splitters pytest

# Inspect dataset samples and statistics
python -m src.ingestion.inspect_dataset

# Run ingestion, chunking, persistence, and reload verification
python -m src.main

# Validate the persisted chunk file
python -m pytest
```

The main script prints the generated and reloaded chunk totals (expected: `10302`) and a sample chunk. The tests expect `data/processed/chunks.jsonl` to exist and validate its count, ID uniqueness, required fields (`chunk_id`, `document_id`, `title`, `text`, `metadata`), and non-empty text. They do not invoke the pipeline automatically, so run `main.py` first if the processed file has not been generated.

## Python concepts used

| Concept | Explanation and small example |
| --- | --- |
| Pandas DataFrame | A table-like object, similar to a database result set or a collection of rows. `pd.read_parquet(path)` loads a Parquet table into a DataFrame. |
| `iterrows()` | Iterates over a DataFrame as `(index, row)` pairs. Here, each `row` provides values for one corpus record. It is easy to understand, though for large data workloads vectorized operations are often faster. |
| Dictionaries | Key-value records, similar to a Java `Map<String, Object>`: `{"document_id": "42", "text": "..."}`. |
| Lists and `append()` | Ordered, resizable collections, similar to `ArrayList`. The loader uses `documents.append(document)` to collect records. |
| Sets | Collections of unique values, similar to `HashSet`. `seen_ids` tracks document IDs already accepted. |
| `split()` and `join()` | `text.split()` divides on whitespace; `" ".join(parts)` joins with one space. Together they collapse repeated whitespace. |
| Vectorized Pandas operations | Apply operations to a whole Series without writing a Python loop. The inspection script uses `corpus["text"].str.split().str.len()` to calculate word counts. |
| `pathlib.Path` | Object-oriented filesystem paths. `Path("data/processed/chunks.jsonl")` supports operations such as `open()` and `parent.mkdir(...)`. |
| JSON serialization and deserialization | `json.dumps(record)` turns a Python dictionary into JSON text; `json.loads(line)` turns JSON text back into Python values. |
| JSONL | A text file containing one complete JSON value on each line. Each line can be parsed independently. |
| List comprehensions | A concise way to build a list from an iterable, similar to mapping in a loop: `[json.loads(line) for line in file]`. |
| Pytest assertions | `assert condition` fails a test when the condition is false. For example, `assert len(chunk_ids) == len(set(chunk_ids))` checks uniqueness. |

## Interview preparation

### 1. Why do we need document ingestion?

**Simple:** Search needs its source data in a consistent, usable form. Ingestion reads documents and prepares them for later indexing.

**Technical:** Ingestion is the boundary between raw source formats and the representation consumed by downstream indexing and retrieval. It is where records are loaded, normalized, validated, enriched with metadata, and assigned stable identifiers. Here the corpus Parquet records are converted into dictionaries with a common schema.

**Example:** A Parquet row with `_id`, `title`, and `text` becomes a record with `document_id`, `title`, `text`, and source metadata.

### 2. Why do we clean documents?

**Simple:** Extra whitespace and invalid or repeated records make data harder to split, inspect, and search.

**Technical:** Normalization reduces superficial variation and makes chunk boundaries and stored text more predictable. Filtering empty identifiers/text and duplicate IDs also protects downstream joins and indexing from invalid or ambiguous records. The current implementation does this basic cleaning, while stronger null and schema validation remains future work.

**Example:** `"  A\n\nclaim  "` becomes `"A claim"` after whitespace normalization.

### 3. What is document chunking?

**Simple:** Chunking splits a long document into smaller text passages.

**Technical:** Retrieval systems commonly index and return passages rather than entire long documents. Smaller units can improve retrieval precision and fit model input limits. This project splits the document text and carries the document title, ID, and metadata into each resulting record.

**Example:** A 2,400-character article becomes several passages of roughly 1,000 characters each.

### 4. Fixed-size vs. recursive chunking?

**Simple:** Fixed-size chunking cuts text at a fixed interval. Recursive chunking tries preferred boundaries first, such as paragraphs and sentences.

**Technical:** Fixed character windows are straightforward and predictable but can split sentences or concepts arbitrarily. Recursive character splitting applies an ordered separator hierarchy and falls back to finer boundaries when a larger semantic boundary cannot satisfy the configured size. This implementation uses character length, not token count, and its sentence separator is the literal `". "`.

### 5. What is chunk overlap?

**Simple:** Overlap repeats some text at the end of one chunk and the beginning of the next so context is not abruptly lost.

**Technical:** A non-zero overlap can preserve cross-boundary context for retrieval and downstream model input, at the cost of duplicated text and a larger index. The configured overlap is 150 characters.

**Example:** If chunk one ends with a definition that continues in chunk two, the shared region can help either chunk make sense when retrieved alone.

### 6. Why use document IDs and chunk IDs?

**Simple:** They let us identify an individual passage and find which original document it came from.

**Technical:** The parent ID supports grouping, deduplication, attribution, and joining search results back to source records. A chunk-level ID distinguishes passages from the same document. IDs here are built from the document ID and a zero-based chunk index.

### 7. Why JSONL instead of a regular JSON array?

**Simple:** JSONL stores one record on each line, which is easy to read and process record by record.

**Technical:** A JSON array requires a surrounding structure and is commonly parsed as one document. JSONL supports line-oriented streaming, incremental inspection, and record-by-record parsing. This code still loads all records into memory when `load_chunks()` is called.

### 8. Why preserve metadata?

**Simple:** Metadata says where a passage came from and helps identify its source.

**Technical:** Metadata enables filtering, provenance, auditing, display, and later joins without embedding those attributes into the passage text. Each chunk currently preserves the document title and `source: scifact` metadata as well as its document ID.

### 9. Difference between Corpus, Queries, and Qrels?

**Simple:** The corpus is what the system searches; queries are what users ask; qrels say which corpus results are relevant to each query.

**Technical:** The corpus maps document IDs to content. The query set supplies query IDs and query text. Qrels are ground-truth relevance judgments linking query IDs to document IDs, often with graded relevance values. An evaluator uses these judgments to compare a ranked result list with known relevant documents. This project currently inspects qrels but does not yet evaluate ranked results.

### 10. What tests are present and what do they validate?

**Simple:** The tests check that the saved chunks have the expected count, unique IDs, required keys, and non-empty text.

**Technical:** `tests/test_chunks.py` reads the JSONL artifact and asserts exactly 10,302 records; verifies that `chunk_id` values are unique; checks that each object contains `chunk_id`, `document_id`, `title`, `text`, and `metadata`; and rejects whitespace-only chunk text. These are artifact-level invariants. They do not test dataset loading, cleaning edge cases, chunk boundary quality, or retrieval relevance.

## Known limitations and future improvements

These are possible next steps; they are not implemented in Step 1:

- Improve missing-value and schema validation before converting values to strings.
- Make chunk size and overlap configurable.
- Explore token-based chunking for model context limits.
- Evaluate chunk quality and boundary behavior on representative documents.
- Add automated validation for source dataset counts, fields, and relationships.
- Generate vector embeddings and implement vector search with cosine similarity.
- Implement BM25 keyword retrieval.
- Combine lexical and semantic results with hybrid retrieval.
- Evaluate retrieval quality against qrels, including Recall@K and other ranking metrics.
