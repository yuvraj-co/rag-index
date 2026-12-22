"""Unit tests for rag-index chunking, retrievers, persistence, and metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_index import RAGIndex, chunk_text, evaluate_retriever, mrr, recall_at_k


class TestRAGIndex(unittest.TestCase):
    def test_chunk_overlap_and_provenance(self) -> None:
        text = " ".join(f"w{i}" for i in range(100))
        chunks = chunk_text(text, source="doc.md", chunk_words=40, overlap_words=10)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].chunk_id, "doc.md::chunk-0")
        # Overlap check: word 30 should be end-window of chunk 0 and start of chunk 1
        self.assertEqual(chunks[1].start_word, 30)
        self.assertIn("w30", chunks[0].text)
        self.assertIn("w30", chunks[1].text)

    def test_hybrid_search_and_persistence(self) -> None:
        idx = RAGIndex(chunk_words=40, overlap_words=10)
        idx.add_document("KV caching stores past keys and values during autoregressive decoding.", "attn.md")
        idx.add_document("Quantization shrinks FP16 weights down to INT4 to save GPU memory.", "quant.md")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "idx.json"
            idx.save(path)
            loaded = RAGIndex.load(path)

        hits = loaded.query("INT4 GPU memory weights", top_k=2, mode="hybrid")
        self.assertTrue(len(hits) >= 1)
        self.assertEqual(hits[0][0].source, "quant.md")

        bm25_hits = loaded.query("KV caching decoding", top_k=1, mode="bm25")
        self.assertEqual(bm25_hits[0][0].source, "attn.md")

        vec_hits = loaded.query("keys values decoding", top_k=1, mode="vector")
        self.assertEqual(vec_hits[0][0].source, "attn.md")

    def test_metrics_and_evaluator(self) -> None:
        self.assertEqual(recall_at_k(["a.md", "b.md", "c.md"], "b.md", 2), 1.0)
        self.assertEqual(recall_at_k(["a.md", "b.md", "c.md"], "c.md", 2), 0.0)
        self.assertAlmostEqual(mrr(["a.md", "b.md", "c.md"], "b.md"), 0.5)

        idx = RAGIndex()
        idx.add_document("BM25 and Reciprocal Rank Fusion improve hybrid retrieval.", "r.md")
        idx.add_document("Cosine decay slows learning rate smoothly during training.", "t.md")
        report = evaluate_retriever(
            idx,
            [{"query": "reciprocal rank fusion retrieval", "expected_source": "r.md"}],
            top_k=2,
        )
        self.assertEqual(report["hybrid"]["recall@2"], 1.0)
        self.assertEqual(report["hybrid"]["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
