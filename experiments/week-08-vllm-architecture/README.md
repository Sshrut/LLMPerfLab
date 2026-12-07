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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-08-vllm-architecture/`. Original raw logs and environment captures are retained privately.
