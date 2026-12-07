import json
import os
import time
from datetime import datetime, timezone

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/prompt_length_runs_fa3.jsonl"

PROMPT_LENGTHS = [
    512,
    2048,
    8192,
    16384,
]

MAX_NEW_TOKENS = 100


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
    attn_implementation="kernels-community/vllm-flash-attn3",
)

model.eval()

torch.cuda.synchronize()

model_load_time = (
    time.perf_counter()
    - load_start
)

print(
    f"Model load time: "
    f"{model_load_time:.3f} sec"
)


# --------------------------------------------------
# Helper:
# create an input with approximately/exactly N tokens
# --------------------------------------------------

def create_prompt(target_tokens):

    base_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Large language models process tokens using "
        "transformer layers and attention mechanisms. "
    )

    # Build a very long source string first
    source_text = base_text * (
        target_tokens
        // 10
        + 100
    )

    # Tokenize WITHOUT special tokens
    token_ids = tokenizer.encode(
        source_text,
        add_special_tokens=False,
    )

    # Keep exactly target_tokens content tokens
    token_ids = token_ids[
        :target_tokens
    ]

    text = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
    )

    return text


# --------------------------------------------------
# Benchmark
# --------------------------------------------------

for target_length in PROMPT_LENGTHS:

    print("\n")
    print("=" * 70)
    print(
        f"TARGET INPUT LENGTH: "
        f"{target_length}"
    )
    print("=" * 70)


    prompt_text = create_prompt(
        target_length
    )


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
        for key, value
        in inputs.items()
    }


    actual_input_tokens = (
        inputs["input_ids"].shape[-1]
    )


    print(
        f"Actual input tokens: "
        f"{actual_input_tokens}"
    )


    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()


    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )


    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )


    generated_ids = (
        outputs[0][actual_input_tokens:]
    )


    output_tokens = len(
        generated_ids
    )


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


    reserved_vram_gb = (
        torch.cuda.memory_reserved()
        / 1024**3
    )


    record = {

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "model":
            "openai/gpt-oss-20b",

        "target_content_tokens":
            target_length,

        "actual_input_tokens":
            actual_input_tokens,

        "max_new_tokens":
            MAX_NEW_TOKENS,

        "output_tokens":
            output_tokens,

        "elapsed_sec":
            elapsed,

        "tokens_per_sec":
            tokens_per_sec,

        "peak_vram_gb":
            peak_vram_gb,

        "allocated_vram_gb":
            allocated_vram_gb,

        "reserved_vram_gb":
            reserved_vram_gb,

        "model_load_time_sec":
            model_load_time,
    }


    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8",
    ) as f:

        f.write(
            json.dumps(record)
            + "\n"
        )


    print(
        f"Output tokens: "
        f"{output_tokens}"
    )

    print(
        f"Elapsed: "
        f"{elapsed:.3f} sec"
    )

    print(
        f"Tokens/sec: "
        f"{tokens_per_sec:.2f}"
    )

    print(
        f"Peak VRAM: "
        f"{peak_vram_gb:.2f} GB"
    )


print("\n")
print(
    f"Saved results to: "
    f"{OUTPUT_FILE}"
)
