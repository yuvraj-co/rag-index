"""Overlapping word-aware document chunking with provenance metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Chunk:
    """A single indexed text chunk linked back to its source document."""

    chunk_id: str
    source: str
    text: str
    start_word: int
    end_word: int

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict) -> "Chunk":
        return cls(**payload)


def chunk_text(
    text: str,
    source: str,
    chunk_words: int = 80,
    overlap_words: int = 20,
) -> List[Chunk]:
    """Splits text into overlapping word windows preserving order and provenance."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_words")

    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks: List[Chunk] = []
    idx = 0
    for start in range(0, len(words), step):
        end = min(len(words), start + chunk_words)
        snippet = " ".join(words[start:end])
        chunks.append(
            Chunk(
                chunk_id=f"{source}::chunk-{idx}",
                source=source,
                text=snippet,
                start_word=start,
                end_word=end,
            )
        )
        idx += 1
        if end >= len(words):
            break

    return chunks
