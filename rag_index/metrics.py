"""Retrieval quality evaluation metrics: Recall@k and Mean Reciprocal Rank (MRR)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .index import RAGIndex


def recall_at_k(retrieved_sources: Sequence[str], relevant_source: str, k: int) -> float:
    """Returns 1.0 if the expected source appears within the top-k hits, else 0.0."""
    return 1.0 if relevant_source in retrieved_sources[:k] else 0.0


def mrr(retrieved_sources: Sequence[str], relevant_source: str) -> float:
    """Returns reciprocal rank (1 / rank) of the first relevant hit, or 0.0."""
    for rank, src in enumerate(retrieved_sources, start=1):
        if src == relevant_source:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    index: RAGIndex,
    queries: Sequence[Dict[str, str]],
    top_k: int = 3,
    modes: Sequence[str] = ("bm25", "vector", "hybrid"),
) -> Dict[str, Dict]:
    """Benchmarks retrieval modes on a labeled list of {query, expected_source} pairs."""
    report: Dict[str, Dict] = {}
    for mode in modes:
        hits_k = 0.0
        rr_sum = 0.0
        per_query: List[Dict] = []

        for item in queries:
            q = item["query"]
            expected = item["expected_source"]
            results = index.query(q, top_k=top_k, mode=mode)
            sources = [chunk.source for chunk, _ in results]
            rec = recall_at_k(sources, expected, top_k)
            rr = mrr(sources, expected)
            hits_k += rec
            rr_sum += rr
            per_query.append(
                {
                    "query": q,
                    "expected": expected,
                    "top_sources": sources,
                    f"recall@{top_k}": rec,
                    "rr": round(rr, 4),
                }
            )

        n = max(1, len(queries))
        report[mode] = {
            f"recall@{top_k}": round(hits_k / n, 4),
            "mrr": round(rr_sum / n, 4),
            "num_queries": len(queries),
            "details": per_query,
        }

    return report
