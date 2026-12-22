"""Persistent RAG index facade for ingesting, saving, loading, and querying."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from .chunker import Chunk, chunk_text
from .retrievers import HybridRetriever


class RAGIndex:
    """Manages chunked documents and builds BM25/Vector/Hybrid search indices."""

    def __init__(
        self,
        chunks: List[Chunk] | None = None,
        chunk_words: int = 80,
        overlap_words: int = 20,
    ) -> None:
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.chunks: List[Chunk] = list(chunks) if chunks else []
        self._retriever: HybridRetriever | None = None

    def _ensure_retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.chunks)
        return self._retriever

    def add_document(self, text: str, source: str) -> int:
        new_chunks = chunk_text(
            text,
            source=source,
            chunk_words=self.chunk_words,
            overlap_words=self.overlap_words,
        )
        self.chunks.extend(new_chunks)
        self._retriever = None
        return len(new_chunks)

    def add_directory(self, directory: str | Path, glob_pattern: str = "*.md") -> int:
        root = Path(directory)
        total = 0
        for path in sorted(root.glob(glob_pattern)):
            if path.is_file():
                total += self.add_document(path.read_text(encoding="utf-8"), source=path.name)
        return total

    def query(
        self, text: str, top_k: int = 5, mode: str = "hybrid"
    ) -> List[Tuple[Chunk, float]]:
        return self._ensure_retriever().search(text, top_k=top_k, mode=mode)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict = {
            "chunk_words": self.chunk_words,
            "overlap_words": self.overlap_words,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RAGIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(c) for c in payload.get("chunks", [])]
        return cls(
            chunks=chunks,
            chunk_words=payload.get("chunk_words", 80),
            overlap_words=payload.get("overlap_words", 20),
        )
