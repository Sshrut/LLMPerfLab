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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-09-vllm-tuning/`. Original raw logs and environment captures are retained privately.


## Known Limitation

During overload experiments E and F, the benchmark client counted HTTP 200 responses as successful requests even when no output tokens were generated. Consequently, the reported success rates and aggregate throughput are overstated.

The original experimental outputs have been retained for transparency. This limitation does not affect the qualitative conclusions regarding request admission and overload behavior.
