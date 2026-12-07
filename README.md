# LLMPerfLab

An independent, hands-on research project investigating the architecture, performance, memory behavior, and scalability of modern Large Language Model inference systems.

## Objective

Understand LLM inference end-to-end, from manual autoregressive token generation and KV-cache management to production inference engines, continuous batching, scheduling, GPU memory optimization, and multi-GPU tensor parallelism.

## Research Areas

- Autoregressive generation and tokenization
- KV-cache behavior and memory consumption
- Asynchronous inference benchmarking
- Prefill and decode performance
- GPU memory and attention implementations
- Static and continuous batching
- Ollama runtime architecture
- vLLM scheduling and performance tuning
- Distributed inference and tensor parallelism

## Technologies

Python, PyTorch, Hugging Face Transformers, FastAPI, CUDA, FlashAttention, Ollama, vLLM, NCCL, NVIDIA H100 and A100 GPUs.

## Models

- GPT-OSS-20B
- GPT-OSS-120B

## Research Methodology

Each experiment focuses on a specific systems question, controlled workload, measurable outcome, and analysis of the observed behavior.

Failed experiments are retained as research findings rather than discarded.


## Repository Status

Research completed. Original experiments, source code, timestamped benchmark results and technical findings are being progressively organized for public release.
