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
OUTPUT_FILE = "/workspace/week3-gpt-oss/benchmarks/latency_breakdown_fa3.jsonl"

ATTENTION_BACKEND = "kernels-community/vllm-flash-attn3"

PROMPT_LENGTHS = [
    512,
    2048,
    8192,
    16384,
]

MAX_NEW_TOKENS = 100

# Multiple runs gives us something more useful than one noisy measurement.
REPEATS = 3


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True,
)

benchmark_run_id = str(uuid.uuid4())


# --------------------------------------------------
# Custom streamer
# --------------------------------------------------

class TimingStreamer:
    """
    model.generate() calls put() once with the prompt first.
    We skip that.

    Subsequent put() calls correspond to generated token steps.
    """

    def __init__(self):
        self.first_put = True
        self.token_timestamps = []
        self.generated_token_count = 0

    def put(self, value):

        # First put contains prompt tokens.
        if self.first_put:
            self.first_put = False
            return

        # Ensure GPU work for this token has completed before timestamping.
        torch.cuda.synchronize()

        now = time.perf_counter()

        token_count = value.numel()

        for _ in range(token_count):
            self.token_timestamps.append(now)

        self.generated_token_count += token_count

    def end(self):
        pass


# --------------------------------------------------
# Percentile helper
# --------------------------------------------------

def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = (len(values) - 1) * p

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    fraction = index - lower

    return (
        values[lower]
        + (values[upper] - values[lower]) * fraction
    )


# --------------------------------------------------
# Create approximately N content tokens
# --------------------------------------------------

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


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


print("Loading model with FlashAttention 3...")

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

print(
    f"GPU: "
    f"{torch.cuda.get_device_name(0)}"
)

print(
    f"Torch: "
    f"{torch.__version__}"
)

print(
    f"Transformers: "
    f"{transformers.__version__}"
)

print(
    f"CUDA: "
    f"{torch.version.cuda}"
)


# --------------------------------------------------
# Benchmark
# --------------------------------------------------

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


    for repeat in range(1, REPEATS + 1):

        print("\n")
        print("=" * 75)
        print(
            f"INPUT TARGET: {target_tokens} | "
            f"ACTUAL: {actual_input_tokens} | "
            f"REPEAT: {repeat}/{REPEATS}"
        )
        print("=" * 75)


        streamer = TimingStreamer()

        torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()

        request_start = time.perf_counter()


        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                streamer=streamer,
            )


        torch.cuda.synchronize()

        request_end = time.perf_counter()


        # ------------------------------------------
        # Token counts
        # ------------------------------------------

        generated_ids = outputs[0][
            actual_input_tokens:
        ]

        output_tokens = len(
            generated_ids
        )


        # ------------------------------------------
        # E2E
        # ------------------------------------------

        e2e_sec = (
            request_end
            - request_start
        )


        # ------------------------------------------
        # TTFT
        # ------------------------------------------

        if streamer.token_timestamps:

            first_token_time = (
                streamer.token_timestamps[0]
            )

            last_token_time = (
                streamer.token_timestamps[-1]
            )

            ttft_sec = (
                first_token_time
                - request_start
            )

        else:

            first_token_time = None
            last_token_time = None
            ttft_sec = None


        # ------------------------------------------
        # ITLs
        # ------------------------------------------

        itls_sec = []

        timestamps = (
            streamer.token_timestamps
        )

        for i in range(
            1,
            len(timestamps)
        ):

            itls_sec.append(
                timestamps[i]
                - timestamps[i - 1]
            )


        if itls_sec:

            mean_itl_ms = (
                statistics.mean(itls_sec)
                * 1000
            )

            median_itl_ms = (
                statistics.median(itls_sec)
                * 1000
            )

            p95_itl_ms = (
                percentile(itls_sec, 0.95)
                * 1000
            )

            decode_tokens_per_sec = (
                1
                / statistics.mean(itls_sec)
            )

        else:

            mean_itl_ms = None
            median_itl_ms = None
            p95_itl_ms = None
            decode_tokens_per_sec = None


        # ------------------------------------------
        # Time after first token
        # ------------------------------------------

        if (
            first_token_time is not None
            and last_token_time is not None
        ):

            decode_window_sec = (
                last_token_time
                - first_token_time
            )

        else:

            decode_window_sec = None


        # ------------------------------------------
        # GPU memory
        # ------------------------------------------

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


        # ------------------------------------------
        # Save
        # ------------------------------------------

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

            "max_new_tokens":
                MAX_NEW_TOKENS,

            "output_tokens":
                output_tokens,

            "ttft_sec":
                ttft_sec,

            "e2e_sec":
                e2e_sec,

            "decode_window_sec":
                decode_window_sec,

            "mean_itl_ms":
                mean_itl_ms,

            "median_itl_ms":
                median_itl_ms,

            "p95_itl_ms":
                p95_itl_ms,

            "decode_tokens_per_sec":
                decode_tokens_per_sec,

            "peak_vram_gb":
                peak_vram_gb,

            "allocated_vram_gb":
                allocated_vram_gb,

            "reserved_vram_gb":
                reserved_vram_gb,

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


        # ------------------------------------------
        # Display
        # ------------------------------------------

        print(
            f"Output tokens:  "
            f"{output_tokens}"
        )

        print(
            f"TTFT:           "
            f"{ttft_sec:.4f} sec"
        )

        print(
            f"E2E:            "
            f"{e2e_sec:.4f} sec"
        )

        print(
            f"Mean ITL:       "
            f"{mean_itl_ms:.2f} ms"
        )

        print(
            f"Median ITL:     "
            f"{median_itl_ms:.2f} ms"
        )

        print(
            f"P95 ITL:        "
            f"{p95_itl_ms:.2f} ms"
        )

        print(
            f"Decode speed:   "
            f"{decode_tokens_per_sec:.2f} tok/s"
        )

        print(
            f"Peak VRAM:      "
            f"{peak_vram_gb:.2f} GB"
        )


print("\nBenchmark complete.")

print(
    f"Results saved to:\n"
    f"{OUTPUT_FILE}"
)

print(
    f"\nBenchmark run ID:\n"
    f"{benchmark_run_id}"
)
