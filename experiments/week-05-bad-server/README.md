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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-05-bad-server/`. Original raw logs and environment captures are retained privately.
