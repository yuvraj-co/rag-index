#!/usr/bin/env python3
"""CLI for ingesting documents, running hybrid queries, and evaluating rag-index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_index import RAGIndex, evaluate_retriever


def cmd_ingest(args: argparse.Namespace) -> None:
    index = RAGIndex(chunk_words=args.chunk_words, overlap_words=args.overlap_words)
    count = index.add_directory(args.docs, glob_pattern=args.glob)
    index.save(args.index)
    print(f"[rag-index] ingested {count} chunks from {args.docs} -> {args.index}")


def cmd_query(args: argparse.Namespace) -> None:
    index = RAGIndex.load(args.index)
    hits = index.query(args.query, top_k=args.top_k, mode=args.mode)
    print(f"Query: {args.query!r} (mode={args.mode}, top_k={args.top_k})\n")
    for rank, (chunk, score) in enumerate(hits, start=1):
        preview = chunk.text[:160].replace("\n", " ")
        print(f"  {rank}. [{score:.5f}] {chunk.chunk_id}")
        print(f"     {preview}...")


def cmd_eval(args: argparse.Namespace) -> None:
    index = RAGIndex.load(args.index)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    report = evaluate_retriever(index, queries, top_k=args.top_k)
    print(f"Retrieval Benchmark (queries={len(queries)}, top_k={args.top_k})")
    print("-" * 46)
    for mode, stats in report.items():
        print(f"  {mode:8s} | Recall@{args.top_k}: {stats[f'recall@{args.top_k}']:.3f} | MRR: {stats['mrr']:.3f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[rag-index] saved eval report -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-index", description="Hybrid RAG retrieval CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Chunk and index markdown/text files")
    p_ing.add_argument("--docs", default="docs")
    p_ing.add_argument("--glob", default="*.md")
    p_ing.add_argument("--index", default="artifacts/index.json")
    p_ing.add_argument("--chunk-words", type=int, default=65)
    p_ing.add_argument("--overlap-words", type=int, default=15)
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Search the indexed chunks")
    p_q.add_argument("query")
    p_q.add_argument("--index", default="artifacts/index.json")
    p_q.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    p_q.add_argument("--top-k", type=int, default=3)
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Benchmark BM25 vs Vector vs Hybrid retrieval")
    p_ev.add_argument("--index", default="artifacts/index.json")
    p_ev.add_argument("--queries", default="eval_queries.json")
    p_ev.add_argument("--top-k", type=int, default=3)
    p_ev.add_argument("--out", default="artifacts/eval_report.json")
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
