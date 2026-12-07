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


## Source coverage

Recovered research summary only. Original source and raw results are not available in this archive.
