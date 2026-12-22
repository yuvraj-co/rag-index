"""rag-index: Zero-dependency hybrid RAG retrieval engine in pure Python."""

from .chunker import Chunk, chunk_text
from .index import RAGIndex
from .metrics import evaluate_retriever, mrr, recall_at_k
from .retrievers import BM25Retriever, HybridRetriever, TFIDFVectorRetriever, tokenize

__all__ = [
    "Chunk",
    "chunk_text",
    "RAGIndex",
    "BM25Retriever",
    "TFIDFVectorRetriever",
    "HybridRetriever",
    "tokenize",
    "recall_at_k",
    "mrr",
    "evaluate_retriever",
]
__version__ = "0.1.0"
