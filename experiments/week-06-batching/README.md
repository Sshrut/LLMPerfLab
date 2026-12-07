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

**Raw archive:** Retained privately; structured publication data is a filtered derivative.


## Source coverage

Source scripts are recovered copies for review. Filtered data is under `results/week-06-batching/`. Original raw logs and environment captures are retained privately.
