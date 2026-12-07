## Week 11 — Controlled cross-engine benchmark

**Status:** Skipped intentionally

**Goal**

Original plan: compare Ollama, vLLM, and optionally SGLang under identical hardware/model/workloads.

**Tests / plan**

- Defined the idea of controlling GPU, model, prompt length, output length, concurrency, request rate, and telemetry while changing only the serving engine.

**Results**

- No new benchmark suite was run.

**Analysis / lesson**

The expected qualitative result (vLLM scaling better under concurrency because of continuous batching) was already supported by Weeks 7-9. The remaining value would have been publication-quality quantitative evidence rather than a fundamentally new systems concept.


## Source coverage

This week was intentionally skipped; no experiment data is claimed.
