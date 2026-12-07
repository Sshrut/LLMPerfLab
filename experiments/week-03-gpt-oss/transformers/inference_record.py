import json
import os
import time
from datetime import datetime, timezone

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/inference_runs.jsonl"


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


print("Loading model...")

load_start = time.perf_counter()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
)

model.eval()

load_elapsed = time.perf_counter() - load_start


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


input_token_count = inputs["input_ids"].shape[-1]


# --------------------------------------------------
# Reset GPU memory statistics for this inference
# --------------------------------------------------

torch.cuda.reset_peak_memory_stats()


# Make sure previous CUDA work has completed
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


# --------------------------------------------------
# Extract generated tokens only
# --------------------------------------------------

generated_ids = outputs[0][input_token_count:]

output_token_count = len(generated_ids)

generated_text = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)


# --------------------------------------------------
# GPU memory
# --------------------------------------------------

allocated_gb = (
    torch.cuda.memory_allocated()
    / 1024**3
)

reserved_gb = (
    torch.cuda.memory_reserved()
    / 1024**3
)

peak_gb = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)


tokens_per_sec = (
    output_token_count / elapsed
    if elapsed > 0
    else None
)


# --------------------------------------------------
# Determine run number
# --------------------------------------------------

run_number = 1

if os.path.exists(OUTPUT_FILE):

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        run_number = (
            sum(1 for line in f if line.strip())
            + 1
        )


# --------------------------------------------------
# Build record
# --------------------------------------------------

record = {
    "run_number": run_number,

    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "model": "openai/gpt-oss-20b",

    "model_path": MODEL_PATH,

    "load_time_sec": load_elapsed,

    "input_tokens": input_token_count,

    "output_tokens": output_token_count,

    "elapsed_sec": elapsed,

    "tokens_per_sec": tokens_per_sec,

    "allocated_vram_gb": allocated_gb,

    "reserved_vram_gb": reserved_gb,

    "peak_vram_gb": peak_gb,

    "generated_text": generated_text
}


# --------------------------------------------------
# Append one JSON object per run
# --------------------------------------------------

with open(
    OUTPUT_FILE,
    "a",
    encoding="utf-8"
) as f:

    f.write(
        json.dumps(record)
        + "\n"
    )


# --------------------------------------------------
# Print result
# --------------------------------------------------

print("\n")
print("=" * 70)
print(f"RUN {run_number}")
print("=" * 70)

print(f"\nModel load time: {load_elapsed:.3f} sec")

print(f"\nInput tokens:  {input_token_count}")
print(f"Output tokens: {output_token_count}")

print(f"\nInference elapsed: {elapsed:.3f} sec")

print(
    f"Output tokens/sec: "
    f"{tokens_per_sec:.2f}"
)

print(
    f"\nAllocated VRAM: "
    f"{allocated_gb:.2f} GB"
)

print(
    f"Reserved VRAM: "
    f"{reserved_gb:.2f} GB"
)

print(
    f"Peak VRAM: "
    f"{peak_gb:.2f} GB"
)

print("\nGenerated text:")
print(generated_text)

print(
    f"\nSaved to: {OUTPUT_FILE}"
)
