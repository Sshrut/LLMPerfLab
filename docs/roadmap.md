# LLMPerfLab Roadmap

## Week 1 — Manual autoregressive generation and KV cache
Status: **Completed**

Understand tokenization, next-token generation, logits shape, and why KV caching matters before using a serving engine.

## Week 2 — Async benchmark harness and streaming metrics
Status: **Completed**

Build a reusable client-side measurement harness before touching production inference engines.

## Week 3 — First cloud GPU: GPT-OSS-20B on H100
Status: **Completed**

Move from local CPU experiments to a real H100 and observe model load, prompt-length behavior, VRAM, attention backends, and failure modes.

## Week 4 — GPU memory laboratory: 20B and 120B
Status: **Completed**

Predict and measure memory use across model size, context length, generation, and batch pressure.

## Week 5 — MINI: naive FastAPI server
Status: **Completed**

Demonstrate experimentally that HTTP concurrency is not GPU batching.

## Week 6 — Manual batching and scheduler simulation
Status: **Completed**

Discover why continuous batching exists by first measuring static batching and its waste.

## Week 7 — Ollama runtime: slots, queues, and context memory
Status: **Completed**

Understand Ollama as a serving runtime: same-model parallel slots, queueing, context provisioning, and memory scaling.

## Week 8 — vLLM architecture
Status: **Completed**

Connect continuous batching, paged KV, chunked prefill, prefix caching, and KV-pressure/preemption to measurements.

## Week 9 — vLLM stress and tuning
Status: **Completed**

Find the operating envelope and learn how scheduler, KV, and overload-control knobs affect latency and throughput.

## Week 10 — SGLang
Status: **Skipped intentionally**

Original plan: learn SGLang serving architecture and compare its design choices with vLLM.

## Week 11 — Controlled cross-engine benchmark
Status: **Skipped intentionally**

Original plan: compare Ollama, vLLM, and optionally SGLang under identical hardware/model/workloads.

## Week 12 — GPT-OSS-120B multi-GPU tensor parallelism
Status: **Completed**

Move from single-GPU serving to distributed inference and quantify memory distribution, NVLink communication overhead, and TP scaling.
