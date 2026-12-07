import json
import os
import statistics
import time
import uuid
from datetime import datetime, timezone

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/prefill_fa3.jsonl"

ATTENTION_BACKEND = "kernels-community/vllm-flash-attn3"

PROMPT_LENGTHS = [
    512,
    2048,
    8192,
    16384,
]

REPEATS = 3

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True,
)

benchmark_run_id = str(uuid.uuid4())


print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


def create_prompt(target_tokens):

    base_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Large language models process tokens using transformer "
        "layers, attention mechanisms, key value caches, and "
        "feed forward networks. "
    )

    source_text = base_text * (
        target_tokens // 10 + 200
    )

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

load_start = time.perf_counter()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    attn_implementation=ATTENTION_BACKEND,
)

model.eval()

torch.cuda.synchronize()

model_load_sec = (
    time.perf_counter()
    - load_start
)

print(
    f"Model load time: "
    f"{model_load_sec:.3f} sec"
)


for target_tokens in PROMPT_LENGTHS:

    prompt_text = create_prompt(
        target_tokens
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
        for key, value in inputs.items()
    }

    actual_input_tokens = (
        inputs["input_ids"].shape[-1]
    )


    for repeat in range(
        1,
        REPEATS + 1
    ):

        print()
        print("=" * 72)

        print(
            f"Target={target_tokens} "
            f"Actual={actual_input_tokens} "
            f"Run={repeat}"
        )

        print("=" * 72)


        torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()

        start = time.perf_counter()


        with torch.no_grad():

            outputs = model(
                **inputs,
                use_cache=True,
            )


        torch.cuda.synchronize()

        end = time.perf_counter()


        prefill_sec = (
            end - start
        )


        tokens_per_sec = (
            actual_input_tokens
            / prefill_sec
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


        cache = outputs.past_key_values


        record = {

            "benchmark_run_id":
                benchmark_run_id,

            "timestamp_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "model":
                "openai/gpt-oss-20b",

            "attention_backend":
                ATTENTION_BACKEND,

            "gpu":
                torch.cuda.get_device_name(0),

            "torch_version":
                torch.__version__,

            "transformers_version":
                transformers.__version__,

            "cuda_version":
                torch.version.cuda,

            "target_content_tokens":
                target_tokens,

            "actual_input_tokens":
                actual_input_tokens,

            "repeat":
                repeat,

            "prefill_sec":
                prefill_sec,

            "prefill_tokens_per_sec":
                tokens_per_sec,

            "peak_vram_gb":
                peak_vram_gb,

            "allocated_vram_gb":
                allocated_vram_gb,

            "reserved_vram_gb":
                reserved_vram_gb,

            "cache_created":
                cache is not None,

            "model_load_sec":
                model_load_sec,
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
            f"Prefill:       "
            f"{prefill_sec:.4f} sec"
        )

        print(
            f"Prefill rate:  "
            f"{tokens_per_sec:.2f} tok/s"
        )

        print(
            f"Peak VRAM:     "
            f"{peak_vram_gb:.2f} GB"
        )

        print(
            f"KV cache:      "
            f"{cache is not None}"
        )


        # Release this run's cache before next run.
        del outputs
        del cache

        torch.cuda.empty_cache()


print()
print("Prefill benchmark complete.")

print(
    f"Results: "
    f"{OUTPUT_FILE}"
)

print(
    f"Benchmark run ID: "
    f"{benchmark_run_id}"
)
