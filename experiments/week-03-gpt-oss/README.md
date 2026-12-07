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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-03-gpt-oss/`. Original raw logs and environment captures are retained privately.
