# Hybrid Retrieval & Reciprocal Rank Fusion

Pure lexical search like Okapi BM25 excels at exact terminology, error codes, identifiers, and rare nouns. Dense or vector similarity search captures broader topical overlap and term weighting across longer passages.

Hybrid retrieval combines both candidate lists using Reciprocal Rank Fusion (RRF), adding 1 / (k + rank) for each retriever without requiring raw score calibration across incompatible scales. RRF consistently improves Recall@k and Mean Reciprocal Rank (MRR) over relying on a single retrieval signal.

Good chunking preserves local context using overlapping word windows so facts spanning paragraph boundaries are never severed.
