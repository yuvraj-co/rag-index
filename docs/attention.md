# Attention Mechanisms & KV Caching

Scaled dot-product attention computes relevance weights between queries and keys using dot products divided by the square root of the head dimension. Softmax turns those scores into a normalized probability distribution over cached value vectors.

During autoregressive decoding, naive Transformers recompute key and value projections for every earlier token at every step. Key-value (KV) caching stores past keys and values in memory so each new token only projects itself and attends against the cached history, cutting decode complexity significantly.

Grouped-query attention (GQA) further reduces KV cache footprint by sharing key and value heads across multiple query heads with minimal quality loss.
