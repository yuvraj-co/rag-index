# Quantization & Efficient Inference

Post-training quantization maps high-precision FP16 or BF16 weights down to lower bit-widths such as INT8 or INT4. Reducing weight precision cuts VRAM footprint and eases memory bandwidth bottlenecks during token generation.

Symmetric quantization uses a zero-point of zero and scales tensor blocks uniformly, while asymmetric quantization adds an offset to preserve skewed activation distributions. Per-channel and group-wise scaling prevent outlier weights from crushing dynamic range across an entire matrix.

Speculative decoding pairs a small fast draft model with a larger verifier model to propose multiple tokens per step while preserving exact target output distribution.
