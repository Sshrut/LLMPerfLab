# LLMPerfLab

**An experimental study of LLM inference systems, GPU memory management, scheduling, performance optimization, and distributed inference.**

LLMPerfLab is an independent, hands-on research project exploring the complete lifecycle of Large Language Model inference — from manual autoregressive generation to multi-GPU production inference engines.

Rather than treating inference frameworks as black boxes, this project investigates the underlying mechanisms, performance bottlenecks, architectural trade-offs, and failure modes through controlled experiments.

## Key Research Findings

| Experiment | Observed Result |
|---|---|
| Static batching | 7.43× higher throughput compared with sequential inference at batch size 8 |
| Variable-length batching | 59.5% wasted decode slots in the tested static batch |
| GPT-OSS-120B memory footprint | Approximately 60.77 GiB checkpoint size and 71.41 GiB GPU memory after loading |
| GPU memory limitations | CUDA OOM at 16K context and batch size 8 under the tested configuration |
| Multi-GPU tensor parallelism | 34.4% higher aggregate throughput at concurrency 8 |
| Multi-GPU decode latency | 25.6% lower mean inter-token latency at concurrency 8 |
| Multi-GPU KV-cache capacity | KV-cache allocation increased from 4.24 GiB on one GPU to 35.69 GiB per GPU with TP=2 |

These findings are specific to the tested models, hardware, software versions, and workload configurations.

## Research Areas

- Tokenization and manual autoregressive generation
- KV-cache implementation and memory behavior
- Asynchronous inference benchmarking and streaming
- Prefill and decode performance
- GPU memory allocation and CUDA OOM analysis
- FlashAttention and attention implementations
- Static batching and continuous-batching simulation
- HTTP concurrency versus GPU batching
- Ollama runtime configuration and request queues
- vLLM scheduling and KV-cache management
- Prefix caching and chunked prefill
- Scheduler stress testing and overload behavior
- Multi-GPU tensor parallelism

## Models and Infrastructure

| Component | Configuration |
|---|---|
| Primary models | GPT-OSS-20B, GPT-OSS-120B |
| GPUs | NVIDIA H100 80GB, NVIDIA A100 80GB |
| Distributed inference | Dual A100 GPUs with NVLink |
| Inference frameworks | Hugging Face Transformers, Ollama, vLLM |
| Programming language | Python |
| API framework | FastAPI |
| GPU software | CUDA, PyTorch, FlashAttention, NCCL |

## Project Roadmap

| Week | Research Area | Status |
|---|---|---|
| 1 | Autoregressive generation and KV cache | Completed |
| 2 | Async benchmark harness and streaming metrics | Completed |
| 3 | GPT-OSS inference on H100 | Completed |
| 4 | GPU memory laboratory | Completed |
| 5 | Naive FastAPI inference server | Completed |
| 6 | Manual batching and scheduler simulation | Completed |
| 7 | Ollama runtime architecture | Completed |
| 8 | vLLM architecture | Completed |
| 9 | vLLM stress testing and tuning | Completed |
| 10 | SGLang | Intentionally skipped |
| 11 | Controlled cross-engine comparison | Intentionally skipped |
| 12 | Multi-GPU tensor parallelism | Completed |

Weeks 10 and 11 were intentionally skipped after the preceding experiments addressed many of their original learning objectives. No controlled three-engine benchmark is claimed.

## Selected Benchmark Results

### Static Batching

| Metric | Sequential | Static Batch (N=8) |
|---|---:|---:|
| Aggregate output throughput | 17.09 tok/s | 126.97 tok/s |
| Wall-clock time | 29.96 s | 4.03 s |

Static batching substantially improved aggregate throughput. However, experiments with variable-length generations demonstrated why static batching can waste execution capacity and motivated the study of continuous batching.

### GPT-OSS-120B Tensor Parallelism

| Concurrency | TP=1 | TP=2 | Speedup |
|---:|---:|---:|---:|
| 1 | 108.7 tok/s | 115.7 tok/s | 1.07× |
| 4 | 327.7 tok/s | 421.3 tok/s | 1.29× |
| 8 | 515.9 tok/s | 693.1 tok/s | 1.34× |

Tensor parallelism increased throughput and available KV-cache capacity, but performance scaling remained sublinear. The experiments illustrate the trade-off between distributed computation, memory capacity, synchronization and communication overhead.

## Evaluation Metrics

- Time to first token (TTFT)
- Inter-token latency (ITL)
- Time per output token (TPOT)
- End-to-end latency
- Request and token throughput
- P50, P95 and P99 latency
- GPU utilization and VRAM consumption
- CPU utilization and system RAM
- KV-cache occupancy
- Queueing and preemption behavior
- Experiment runtime and failure conditions

## Research Methodology

Each experiment investigates a specific systems question through the following process:

1. Define the research question.
2. Form a hypothesis.
3. Identify independent and controlled variables.
4. Execute the experiment.
5. Collect performance and resource telemetry.
6. Analyze results and unexpected behavior.
7. Document findings, limitations and failures.

Failed experiments are retained as part of the research process.

## Repository Structure

- `experiments/` — Experimental implementations, configurations and individual research summaries.
- `results/` — Sanitized benchmark results and resource telemetry.
- `docs/` — Research roadmap, consolidated findings, experiment chronology and publication notes.

## Research Documentation

- [Master Research Report](docs/research-report.md)
- [Project Roadmap](docs/roadmap.md)
- [Experiment Timestamps](docs/experiment-timestamps.tsv)
- [Publication Notes](docs/publication-notes.md)

## Reproducibility and Data Privacy

The repository preserves available original experiment timestamps and research measurements.

Sensitive environment captures, infrastructure identifiers, raw response bodies, generated content and unnecessary machine-specific logs have been excluded from the public dataset.

Some experimental scripts retain their original workspace conventions and may require path or dependency adjustments before execution.

Original raw archives for Weeks 1 and 2 are unavailable; those weeks are represented by recovered research documentation.

## Project Timeline

Research and experimentation were conducted between August and October 2026.

The repository was organized and published in December 2026. Original experiment timestamps, benchmark results, and research findings have been preserved wherever available.

The Git commit history reflects the subsequent organization and publication of the research artifacts.

## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for details.
