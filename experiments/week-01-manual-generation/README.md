## Week 1 — Manual autoregressive generation and KV cache

**Status:** Completed

**Goal**

Understand tokenization, next-token generation, logits shape, and why KV caching matters before using a serving engine.

**Tests / plan**

- Downloaded tokenizer/config only and inspected token IDs, decode/encode round-trips, and chat formatting.
- Ran a manual GPT-2 forward pass; interpreted logits shape (batch, sequence, vocabulary) and used the final-token logits for next-token selection.
- Implemented an autoregressive loop without KV cache, then inspected past_key_values and the per-layer cache structure.
- Intentionally passed an incorrect tensor shape to learn from the failure trace.

**Results**

- Confirmed that generation without KV cache repeatedly recomputes earlier tokens.
- Established the mental model that every transformer layer maintains cached K/V state and that the next token only needs new K/V plus the historical cache.

**Analysis / lesson**

This week built the foundation for every later serving experiment: token-level generation is sequential, but most prior context computation can be reused through KV state.


## Source coverage

Recovered research summary only. Original source and raw results are not available in this archive.
