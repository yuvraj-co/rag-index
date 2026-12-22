# Evaluating LLM Systems

Offline LLM evaluation combines deterministic assertions (exact match, regex, JSON schema validation) with graded quality metrics like token F1 and rubric scoring. Deterministic checks catch structural regressions immediately in CI.

Always compare candidate models or prompt revisions on the same pinned dataset and log latency percentiles (p50, p95) alongside accuracy. Tracking per-case regression deltas surfaces subtle trade-offs before shipping to production users.

Validation splits should be isolated from prompt-tuning examples to prevent overfitting instructions to the benchmark.
