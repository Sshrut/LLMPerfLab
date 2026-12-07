import json
import os
import time
from datetime import datetime, timezone

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/warm_inference_runs.jsonl"

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
load_start = time.perf_counter()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
)

model.eval()

torch.cuda.synchronize()
load_time = time.perf_counter() - load_start

print(f"Model load time: {load_time:.3f} sec")


messages = [
    {
        "role": "user",
        "content": "Explain KV cache in one short paragraph."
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

input_tokens = inputs["input_ids"].shape[-1]


for run_number in range(1, 4):

    print("\n" + "=" * 70)
    print(f"INFERENCE RUN {run_number}")
    print("=" * 70)

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    generated_ids = outputs[0][input_tokens:]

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
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "run_number": run_number,

        "model": "openai/gpt-oss-20b",

        "model_load_time_sec": load_time,

        "input_tokens": input_tokens,

        "output_tokens": output_tokens,

        "elapsed_sec": elapsed,

        "tokens_per_sec": tokens_per_sec,

        "peak_vram_gb": peak_vram_gb,

        "allocated_vram_gb": allocated_vram_gb,
    }

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(json.dumps(record) + "\n")

    print(f"Input tokens:   {input_tokens}")
    print(f"Output tokens:  {output_tokens}")
    print(f"Elapsed:        {elapsed:.3f} sec")
    print(f"Tokens/sec:     {tokens_per_sec:.2f}")
    print(f"Peak VRAM:      {peak_vram_gb:.2f} GB")


print(f"\nSaved results to: {OUTPUT_FILE}")
