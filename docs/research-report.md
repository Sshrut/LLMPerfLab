# LLMPerfLab — Master Project Report

**Scope:** End-to-end study of LLM inference, memory, batching, serving runtimes, vLLM scheduling/tuning, and multi-GPU tensor parallelism.

## Project philosophy

- Build first, induce failures intentionally, preserve raw logs, and analyze only after the full suite is archived.
- Capture GPU utilization/VRAM, CPU utilization/system RAM, latency, throughput, queueing, and runtime-native metrics together.
- Keep the work publishable as a technical lab notebook; deep systems understanding takes priority over polish.

## Roadmap status

- Week 1: Manual autoregressive generation and KV cache — **Completed**
- Week 2: Async benchmark harness and streaming metrics — **Completed**
- Week 3: First cloud GPU: GPT-OSS-20B on H100 — **Completed**
- Week 4: GPU memory laboratory: 20B and 120B — **Completed**
- Week 5: MINI: naive FastAPI server — **Completed**
- Week 6: Manual batching and scheduler simulation — **Completed**
- Week 7: Ollama runtime: slots, queues, and context memory — **Completed**
- Week 8: vLLM architecture — **Completed**
- Week 9: vLLM stress and tuning — **Completed**
- Week 10: SGLang — **Skipped intentionally**
- Week 11: Controlled cross-engine benchmark — **Skipped intentionally**
- Week 12: GPT-OSS-120B multi-GPU tensor parallelism — **Completed**

---

## Week 1 — Manual autoregressive generation and KV cache

**Status:** Completed

**Goal**

Understand tokenization, next-token generation, logits shape, and why KV caching matters before using a serving engine.

**Tests / plan**

- Downloaded tokenizer/config only and inspected token IDs, decode/encode round-trips, and chat formatting.
- Ran a manual GPT-2 forward pass; interpreted logits shape (batch, sequence, vocabulary) and used the final-token logits for next-token selection.
- Implemented an autoregressive loop without KV cache, then inspected past_key_values and the per-layer cache structure.
- Intentionally passed an incorrect tensor shape to learn from the failure trace.

**Results**

- Confirmed that generation without KV cache repeatedly recomputes earlier tokens.
- Established the mental model that every transformer layer maintains cached K/V state and that the next token only needs new K/V plus the historical cache.

**Analysis / lesson**

This week built the foundation for every later serving experiment: token-level generation is sequential, but most prior context computation can be reused through KV state.

---

## Week 2 — Async benchmark harness and streaming metrics

**Status:** Completed

**Goal**

Build a reusable client-side measurement harness before touching production inference engines.

**Tests / plan**

- Built an async streaming client plus a fake FastAPI server with delayed chunks and injected failures.
- Recorded request_id, request number, engine/model, send/first-token/last-token timestamps, input/output tokens, TTFT, E2E, ITLs, HTTP status, errors, concurrency, and request rate.
- Stored raw runs as JSONL and separated concurrency from request-arrival rate.

**Results**

- Validated failure capture with connection errors and zero-output requests.
- Established the distinction between N total requests, N in-flight requests, and requests/second.

**Analysis / lesson**

The harness became the measurement pattern used later: do not trust one latency number; capture streaming timing, throughput, status, and resource telemetry together.

---

## Week 3 — First cloud GPU: GPT-OSS-20B on H100

**Status:** Completed

**Goal**

Move from local CPU experiments to a real H100 and observe model load, prompt-length behavior, VRAM, attention backends, and failure modes.

**Tests / plan**

- Used an NVIDIA H100 PCIe (~80 GB), GPT-OSS-20B, Transformers, and environment capture.
- Measured repeated inference runs, prompt-length sweeps, prefill/decode behavior, and VRAM.
- Attempted eager attention, SDPA, and FlashAttention 3 paths; intentionally preserved failures rather than hiding them.

**Results**

- Warm inference runs generated 100 tokens at about 10.7-11.4 tok/s with ~12.9 GiB allocated model memory.
- At ~8K input tokens the eager-attention run peaked around 38.2 GiB VRAM.
- Long-context eager attention OOMed while trying to allocate 32.26 GiB for the attention score matmul; GPU total was 79.18 GiB with ~30.38 GiB free before the failed allocation.
- FA3 attempt failed because the available prebuilt kernel variants did not match the installed Torch 2.8 ABI; this was an environment/kernel compatibility failure, not an OOM.

**Analysis / lesson**

The main lesson was that attention implementation matters enormously at long context. A model that fits by weight size can still fail because temporary attention activations scale badly. Environment compatibility is also part of systems performance work.

**Raw archive:** `raw-results/week3-gpt-oss-results.tar.gz`

---

## Week 4 — GPU memory laboratory: 20B and 120B

**Status:** Completed

**Goal**

Predict and measure memory use across model size, context length, generation, and batch pressure.

**Tests / plan**

- Measured model-load memory for GPT-OSS-20B and GPT-OSS-120B on H100.
- Swept 2K/4K/8K/16K/32K/64K contexts for both models.
- Measured TTFT, E2E, predicted KV size, Torch/NVML memory, GPU utilization, and generation rate.
- Stress-tested GPT-OSS-120B at 16K context with batch sizes 1/2/4/8.

**Results**

- 20B checkpoint: ~12.82 GiB; NVML after load ~17.27 GiB.
- 120B checkpoint: ~60.77 GiB; NVML after load ~71.41 GiB.
- For 120B, TTFT rose from ~0.19 s at 2K context to ~4.49 s at 64K; NVML peak rose to ~74.0 GiB.
- 120B at 16K context succeeded at batch 1/2/4; batch 8 OOMed. The failed run reached ~78.52 GiB and then could not allocate another 3.52 GiB.

**Analysis / lesson**

Weights are only the baseline. Context length, batch size, KV state, activations, allocator reserve, and temporary kernels determine the true safe operating envelope.

**Raw archive:** `raw-results/week4-gpu-memory-results.tar.gz`

---

## Week 5 — MINI: naive FastAPI server

**Status:** Completed

**Goal**

Demonstrate experimentally that HTTP concurrency is not GPU batching.

**Tests / plan**

- Compared an async endpoint containing blocking model.generate() work with a threaded variant.
- Swept client concurrency and captured wall time, failures, GPU, VRAM, CPU, and RAM.
- Kept this week intentionally small to bridge raw model generation and scheduler design.

**Results**

- Async wall time grew from ~8.83 s at c1 to ~78.98 s at c16, illustrating serialization/blocking behavior.
- Threaded c1 completed in ~5.51 s, but c4/c8/c16 degraded to ~61.5/~184.6/~346.9 s.
- Threaded c32 and c100 failed/time-limited around 600 s.

**Analysis / lesson**

More HTTP requests or more Python threads do not create an efficient GPU batch. Without an inference scheduler, concurrent requests can simply contend for the same device and make everyone slower.

**Raw archive:** `raw-results/week5-bad-server-results.tar.gz`

---

## Week 6 — Manual batching and scheduler simulation

**Status:** Completed

**Goal**

Discover why continuous batching exists by first measuring static batching and its waste.

**Tests / plan**

- Compared sequential individual generation vs static batches at N=1/2/4/8.
- Ran an uneven batch with output budgets 20/100/500/1000 tokens to quantify wasted decode slots.
- Built a scheduler simulation comparing static batching with continuous slot reuse.

**Results**

- N=8 sequential: ~29.96 s wall, ~17.09 output tok/s.
- N=8 static batch: ~4.03 s wall, ~126.97 output tok/s.
- Uneven static batch used only 40.5% of decode slots; 2,380 of 4,000 slots were wasted (~59.5%).
- Scheduler simulation: static slot utilization ~43.1%; continuous simulation reached 100% useful slots by immediately admitting a new request when one completed.

**Analysis / lesson**

Static batching proves the throughput value of batching, but variable-length requests expose padding/slot waste. Continuous batching is fundamentally dynamic slot reuse, not magic faster arithmetic for a single request.

**Raw archive:** `raw-results/week6-batching-results.tar.gz`

---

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

**Raw archive:** `raw-results/week7-ollama-results.tar.gz`

---

## Week 8 — vLLM architecture

**Status:** Completed

**Goal**

Connect continuous batching, paged KV, chunked prefill, prefix caching, and KV-pressure/preemption to measurements.

**Tests / plan**

- A: staggered requests to prove continuous batch membership changes while a long decode is running.
- B: 2K/8K/16K/32K and mixed prompts to measure paged-KV occupancy.
- C: chunked prefill ON vs OFF while a long decode is active.
- D: automatic prefix caching with an 8,192-token shared prefix plus 256-token unique suffix.
- E: fixed 1 GiB KV pool with c4/c8/c12/c16 pressure.

**Results**

- A: 4 requests completed in ~9.87 s with ~199.5 output tok/s; after warm/JIT effects, scheduler logs showed context and generation tokens sharing the same 2,048-token iteration budget.
- B: TTFT rose with prompt length (~0.13 s at 2K to ~1.31 s at 32K); mixed peak KV occupancy was only ~2.58% while physical VRAM stayed preallocated.
- C: chunked ON finished in ~7.61 s at ~218.6 tok/s vs OFF ~11.88 s/~140.1 tok/s, with OFF additionally contaminated by first-time Triton JIT. Chunking split the 24K prefill across iterations so decode continued.
- D: prefix caching reduced later cache-hit requests from 8,448 computed prompt tokens to 256; cache-hit TTFT fell to roughly 60-68 ms versus ~240 ms uncached steady state.
- E: c4 peaked ~71.7% KV with 0 preemptions; c8/c12/c16 reached ~100% and produced 3/4/5 preemption events respectively, plus growing capacity waits and severe TTFT tails.

**Analysis / lesson**

vLLM uses a fixed/preallocated KV block pool and a dynamic scheduler. Paged allocation happens from the start; when the configured pool becomes constrained, the engine waits/preempts rather than automatically expanding the pool. Chunk size and prefix reuse directly change prefill/TTFT behavior.

**Raw archive:** `raw-results/week8-vllm-results.tar.gz`

---

## Week 9 — vLLM stress and tuning

**Status:** Completed

**Goal**

Find the operating envelope and learn how scheduler, KV, and overload-control knobs affect latency and throughput.

**Tests / plan**

- A: open-loop request-rate sweep 0.5→16 req/s.
- B: max_num_seqs 8/16/32/64.
- C: max_num_batched_tokens 512/1024/2048/4096/8192 on alternating 1K/16K prompts.
- D: explicit KV cache 1/2/4/8 GiB.
- E: request-count backpressure via max_num_queued_reqs.
- F: queued-prefill-token backpressure via max_num_queued_tokens.
- G: deliberate oversized KV allocation to force startup failure.

**Results**

- A: the saturation knee began around 8-12 req/s; waiting appeared at 12+ while KV occupancy remained ~3% and preemptions stayed zero.
- B: max_num_seqs=64 drained the 64-request burst fastest (~6.68 s, ~2,452 tok/s) but worsened mean ITL to ~16.9 ms; seqs=8 had ~1,013 tok/s but ~7.2 ms ITL.
- C: 2,048 batched tokens was the best balance for this mixed workload (~665 tok/s, TTFT p50 ~1.60 s). 512 underfed prefill progress; 8,192 created large prefill/decode interference and fell to ~466 tok/s.
- D: 1 GiB caused ~99% KV pressure, a preemption, and p95 TTFT ~9.6 s; 2 GiB removed the tail problem (p95 ~1.92 s), while 4/8 GiB added little for this workload.
- E/F: explicit queue limits protected the server by refusing excess work instead of letting TTFT grow without bound. Streaming semantics meant the client could see HTTP 200 headers before the stream terminated with QueueOverflowError/MaxQueuedTokensError and no first token.
- G: a requested 70 GiB KV pool failed at startup with CUDA OOM because model/runtime memory left less free VRAM than the explicit request.

**Analysis / lesson**

Tuning is a workload-specific tradeoff. More active sequences can increase aggregate throughput while worsening per-user ITL; too-small or too-large token budgets are both bad. The correct production limit is often a latency/queueing SLO, not “accept everything.”

**Raw archive:** `raw-results/week9-vllm-results.tar.gz`

---

## Week 10 — SGLang

**Status:** Skipped intentionally

**Goal**

Original plan: learn SGLang serving architecture and compare its design choices with vLLM.

**Tests / plan**

- Reviewed the concept at a high level instead of running a full hands-on suite.

**Results**

- Key concept retained: SGLang is another high-performance LLM serving engine; its signature prefix-reuse design is RadixAttention.

**Analysis / lesson**

The hands-on week was skipped because continuous batching, KV management, chunked prefill, prefix reuse, and overload behavior had already been learned deeply through vLLM. Running another similar suite offered limited new learning value.

---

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

---

## Week 12 — GPT-OSS-120B multi-GPU tensor parallelism

**Status:** Completed

**Goal**

Move from single-GPU serving to distributed inference and quantify memory distribution, NVLink communication overhead, and TP scaling.

**Tests / plan**

- Used 2× A100-SXM4-80GB on one node with NV12/NVLink topology and vLLM tensor parallelism.
- Ran GPT-OSS-120B TP=1 and TP=2 with identical 2K-input/256-output workloads at c1/c4/c8.
- Measured per-GPU VRAM/utilization plus TTFT, ITL, throughput, CPU, and RAM.
- Ran TP=2 long-context tests at ~8K and ~15K input, concurrency 4.

**Results**

- TP=1 output throughput: ~108.7 / 327.7 / 515.9 tok/s at c1/c4/c8.
- TP=2 output throughput: ~115.7 / 421.3 / 693.1 tok/s, corresponding to ~1.07× / 1.29× / 1.34× speedup.
- At c8, mean ITL improved from ~15.26 ms (TP=1) to ~11.35 ms (TP=2).
- TP=1 model weights consumed ~65.97 GiB and left ~4.24 GiB KV cache (~61,760-token capacity).
- TP=2 distributed weights to ~34.38 GiB per GPU and provided ~35.69 GiB KV per GPU; reported KV capacity was ~1,039,424 tokens.
- Long-context TP=2: 8K+c4 mean TTFT ~1.06 s and ~271.9 output tok/s; ~15K+c4 mean TTFT ~2.43 s and ~197.3 tok/s.

**Analysis / lesson**

Tensor parallelism is not two independent servers. Both GPUs cooperate on every layer and repeatedly communicate through NCCL/NVLink, so scaling is sublinear. The biggest gain was not only speed: sharding the model dramatically increased KV headroom and serving capacity.

**Raw archive:** `raw-results/week12-multigpu-results.tar.gz`

---

## Project-level conclusions

1. KV cache is central to inference efficiency, but the way an engine allocates, reuses, and pressures KV memory determines serving behavior.
2. HTTP concurrency, Python threading, GPU batching, and request arrival rate are different concepts; conflating them leads to misleading performance conclusions.
3. Static batching improves throughput, but continuous batching is what makes variable-length multi-user serving efficient.
4. Long-context performance is often governed by prefill cost, attention implementation, KV capacity, and scheduler token budgets—not model weights alone.
5. GPU utilization alone is not a sufficient efficiency metric; two configurations can both report ~100% GPU while delivering very different token throughput and user latency.
6. Production overload control may intentionally reject work to protect TTFT and tail latency.
7. Tensor parallelism improves memory headroom and can improve throughput/latency, but communication makes scaling sublinear.

## Raw-data coverage

The downloadable bundle includes raw archives for Weeks 3, 4, 5, 6, 7, 8, 9, and 12. Weeks 1-2 are represented by the project report because no raw tar archives were available in the current workspace. Weeks 10-11 were intentionally skipped.
