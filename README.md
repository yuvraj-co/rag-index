# rag-index

A zero-dependency **Hybrid RAG & Vector Search Engine** implemented in pure Python.

Combines **Okapi BM25** lexical search, **sublinear TF-IDF cosine vector similarity**, and **Reciprocal Rank Fusion (RRF)** with overlapping document chunking, JSON index persistence, and an automated **Recall@k / MRR** evaluation harness.

## Features

- **Overlapping Document Chunker** ([`chunker.py`](rag_index/chunker.py)) — word-window chunking with configurable overlap and source provenance.
- **Triple Retrieval Modes** ([`retrievers.py`](rag_index/retrievers.py)) — `bm25`, `vector` (sparse cosine TF-IDF), and `hybrid` (RRF fusion).
- **Persistent JSON Index** ([`index.py`](rag_index/index.py)) — save/load pre-chunked indices without external databases.
- **Evaluation Harness** ([`metrics.py`](rag_index/metrics.py)) — compares BM25 vs Vector vs Hybrid using `Recall@k` and `MRR`.

## Quickstart

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Ingest sample AI docs
python3 cli.py ingest --docs docs --index artifacts/index.json

# Run a hybrid search query
python3 cli.py query "how does KV caching reduce recomputation" --mode hybrid --top-k 3

# Benchmark BM25 vs Vector vs Hybrid
python3 cli.py eval --index artifacts/index.json --queries eval_queries.json --top-k 3
```
