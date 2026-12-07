import json
import os
import time
import uuid
from datetime import datetime, timezone

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/kv_cache_fa3.jsonl"
ATTENTION_BACKEND = "kernels-community/vllm-flash-attn3"

PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 100
REPEATS = 3

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

benchmark_run_id = str(uuid.uuid4())


print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)


def create_prompt(target_tokens):
    base_text = (
        "Large language model inference consists of prompt prefill "
        "followed by autoregressive token generation. KV cache stores "
        "previous key and value tensors so past tokens do not need to "
        "be recomputed during every decoding step. "
    )

    source_text = base_text * (target_tokens // 10 + 200)

    token_ids = tokenizer.encode(
        source_text,
        add_special_tokens=False,
    )

    token_ids = token_ids[:target_tokens]

    return tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
    )


print("Loading GPT-OSS-20B with FA3...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    attn_implementation=ATTENTION_BACKEND,
)

model.eval()

torch.cuda.synchronize()


prompt_text = create_prompt(PROMPT_TOKENS)

messages = [
    {
        "role": "user",
        "content": prompt_text,
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)

inputs = {
    key: value.to(model.device)
    for key, value in inputs.items()
}

actual_input_tokens = inputs["input_ids"].shape[-1]

print(f"Actual input tokens: {actual_input_tokens}")


for use_cache in [True, False]:

    for repeat in range(1, REPEATS + 1):

        print()
        print("=" * 70)
        print(
            f"use_cache={use_cache} "
            f"run={repeat}/{REPEATS}"
        )
        print("=" * 70)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=use_cache,
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        generated_ids = outputs[0][actual_input_tokens:]
        output_tokens = len(generated_ids)

        tokens_per_sec = (
            output_tokens / elapsed
            if elapsed > 0
            else None
        )

        peak_vram_gb = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        allocated_vram_gb = (
            torch.cuda.memory_allocated()
            / 1024**3
        )

        record = {
            "benchmark_run_id": benchmark_run_id,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "model": "openai/gpt-oss-20b",
            "attention_backend": ATTENTION_BACKEND,
            "gpu": torch.cuda.get_device_name(0),
            "actual_input_tokens": actual_input_tokens,
            "max_new_tokens": MAX_NEW_TOKENS,
            "use_cache": use_cache,
            "repeat": repeat,
            "output_tokens": output_tokens,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tokens_per_sec,
            "peak_vram_gb": peak_vram_gb,
            "allocated_vram_gb": allocated_vram_gb,
        }

        with open(
            OUTPUT_FILE,
            "a",
            encoding="utf-8",
        ) as f:
            f.write(json.dumps(record) + "\n")

        print(f"Output tokens: {output_tokens}")
        print(f"Elapsed:       {elapsed:.3f} sec")
        print(f"Tokens/sec:    {tokens_per_sec:.2f}")
        print(f"Peak VRAM:     {peak_vram_gb:.2f} GB")


print()
print("KV cache benchmark complete.")
print(f"Results: {OUTPUT_FILE}")
print(f"Run ID: {benchmark_run_id}")
