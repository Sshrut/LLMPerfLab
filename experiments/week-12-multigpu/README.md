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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-12-multigpu/`. Original raw logs and environment captures are retained privately.
