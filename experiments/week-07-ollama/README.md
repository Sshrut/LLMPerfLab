## Week 7 — Ollama runtime: slots, queues, and context memory

**Status:** Completed

**Goal**

Understand Ollama as a serving runtime: same-model parallel slots, queueing, context provisioning, and memory scaling.

**Tests / plan**

- Swept OLLAMA_NUM_PARALLEL=1/2/4 with GPT-OSS-20B and concurrency tests.
- Compared context provisioning at 4K and 16K.
- Tested OLLAMA_MAX_QUEUE behavior with a loaded compatible runner.
- Captured Ollama version/config, model state, GPU telemetry, request timing, and queue behavior.

**Results**

- Parallelism created real same-model slots: p2 showed requests completing in pairs; p4 allowed four simultaneous slots.
- More slots reduced queueing/raised aggregate throughput but reduced per-request decode speed because slots shared the GPU.
- Provisioned KV/context memory scaled with context × parallelism: examples included ~96 MiB at p1×4K, ~384 MiB at p1×16K or p4×4K, and ~1.5 GiB at p4×16K.
- OLLAMA_MAX_QUEUE=2 did not reject eight same-model requests to an already-loaded compatible runner; source inspection showed that loaded-runner requests bypass the scheduler pending model/runner queue governed by MAX_QUEUE.

**Analysis / lesson**

Ollama parallelism is slot-based rather than vLLM-style dynamic continuous batching. Queue semantics also depend on whether the request can reuse an already-loaded compatible runner.

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-07-ollama/`. Original raw logs and environment captures are retained privately.
