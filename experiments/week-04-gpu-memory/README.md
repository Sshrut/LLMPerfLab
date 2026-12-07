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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-04-gpu-memory/`. Original raw logs and environment captures are retained privately.
