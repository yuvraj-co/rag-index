"""Lexical (Okapi BM25), Vector (TF-IDF Cosine), and Hybrid (RRF) retrievers."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "is", "are", "was", "were", "be", "been", "this",
        "that", "it", "as", "from", "can", "into", "their", "they", "them",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercases and extracts alphanumeric tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


class BM25Retriever:
    """Okapi BM25 lexical retriever over indexed chunks."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = [tokenize(c.text) for c in self.chunks]
        self.doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: List[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_len: float = (
            sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        )

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        n_docs = len(self.chunks)
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        scores: List[Tuple[int, float]] = []
        avg_l = max(1e-9, self.avg_len)
        for i, counts in enumerate(self.doc_freqs):
            doc_len = self.doc_lens[i]
            score = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * doc_len / avg_l)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((i, score))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [(self.chunks[i], round(s, 6)) for i, s in scores[:top_k]]


class TFIDFVectorRetriever:
    """Sparse sublinear TF-IDF cosine similarity retriever."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        n_docs = len(self.chunks)
        tokenized = [tokenize(c.text) for c in self.chunks]

        df: Counter[str] = Counter()
        for toks in tokenized:
            for term in set(toks):
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

        self.doc_vectors: List[Dict[str, float]] = []
        for toks in tokenized:
            self.doc_vectors.append(self._vectorize(toks))

    def _vectorize(self, tokens: Sequence[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        vec: Dict[str, float] = {}
        for term, count in tf.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            vec[term] = (1.0 + math.log(count)) * idf

        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        q_vec = self._vectorize(tokenize(query))
        if not q_vec or not self.chunks:
            return []

        scores: List[Tuple[int, float]] = []
        for i, d_vec in enumerate(self.doc_vectors):
            if not d_vec:
                continue
            dot = sum(w * d_vec[term] for term, w in q_vec.items() if term in d_vec)
            if dot > 0.0:
                scores.append((i, dot))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [(self.chunks[i], round(s, 6)) for i, s in scores[:top_k]]


class HybridRetriever:
    """Fuses BM25 and TF-IDF Vector rankings via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: Sequence[Chunk], rrf_k: int = 60) -> None:
        self.chunks = list(chunks)
        self.chunk_map: Dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(self.chunks)
        self.vector = TFIDFVectorRetriever(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        pool_size: int = 20,
    ) -> List[Tuple[Chunk, float]]:
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode == "vector":
            return self.vector.search(query, top_k=top_k)
        if mode != "hybrid":
            raise ValueError(f"Unknown retrieval mode: {mode!r}")

        bm25_hits = self.bm25.search(query, top_k=pool_size)
        vec_hits = self.vector.search(query, top_k=pool_size)

        fused: Dict[str, float] = {}
        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (chunk, _) in enumerate(vec_hits, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
        return [(self.chunk_map[cid], round(score, 6)) for cid, score in ranked[:top_k]]
