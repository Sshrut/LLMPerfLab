import argparse
import csv
import gc
import json
import os
import statistics
import threading
import time
import traceback
from pathlib import Path

import torch
from pynvml import (
    nvmlInit,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetUtilizationRates,
    nvmlDeviceGetPowerUsage,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


FA3 = "kernels-community/vllm-flash-attn3"


parser = argparse.ArgumentParser()

parser.add_argument(
    "--model-path",
    required=True,
)

parser.add_argument(
    "--model-name",
    required=True,
)

parser.add_argument(
    "--mode",
    choices=["context", "batch"],
    required=True,
)

parser.add_argument(
    "--contexts",
    nargs="+",
    type=int,
    default=[
        2048,
        4096,
        8192,
        16384,
        32768,
        65536,
    ],
)

parser.add_argument(
    "--context",
    type=int,
    default=16384,
)

parser.add_argument(
    "--batch-sizes",
    nargs="+",
    type=int,
    default=[1, 2, 4, 8],
)

parser.add_argument(
    "--output-tokens",
    type=int,
    default=64,
)

args = parser.parse_args()


ROOT = Path("/workspace/week4-gpu-memory")

RESULT_DIR = ROOT / "results"
TELEMETRY_DIR = ROOT / "telemetry"
FAILURE_DIR = ROOT / "failures"

RESULT_DIR.mkdir(exist_ok=True)
TELEMETRY_DIR.mkdir(exist_ok=True)
FAILURE_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# NVML
# --------------------------------------------------

nvmlInit()

NVML_HANDLE = nvmlDeviceGetHandleByIndex(0)


def nvml_memory_gib():
    info = nvmlDeviceGetMemoryInfo(
        NVML_HANDLE
    )

    return info.used / 1024**3


class GPUMonitor:

    def __init__(self, interval=0.1):
        self.interval = interval
        self.samples = []
        self.running = False
        self.thread = None

    def _run(self):

        start = time.perf_counter()

        while self.running:

            try:
                mem = nvmlDeviceGetMemoryInfo(
                    NVML_HANDLE
                )

                util = nvmlDeviceGetUtilizationRates(
                    NVML_HANDLE
                )

                try:
                    power = (
                        nvmlDeviceGetPowerUsage(
                            NVML_HANDLE
                        )
                        / 1000
                    )
                except Exception:
                    power = None

                self.samples.append({
                    "t_sec":
                        time.perf_counter()
                        - start,

                    "memory_used_gib":
                        mem.used / 1024**3,

                    "gpu_util_pct":
                        util.gpu,

                    "memory_util_pct":
                        util.memory,

                    "power_w":
                        power,
                })

            except Exception:
                pass

            time.sleep(
                self.interval
            )

    def start(self):

        self.samples = []
        self.running = True

        self.thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self.thread.start()

    def stop(self):

        self.running = False

        if self.thread:
            self.thread.join()

        return self.summary()

    def summary(self):

        if not self.samples:
            return {
                "nvml_peak_gib": None,
                "gpu_util_avg_pct": None,
                "gpu_util_max_pct": None,
            }

        return {
            "nvml_peak_gib":
                max(
                    x["memory_used_gib"]
                    for x in self.samples
                ),

            "gpu_util_avg_pct":
                statistics.mean(
                    x["gpu_util_pct"]
                    for x in self.samples
                ),

            "gpu_util_max_pct":
                max(
                    x["gpu_util_pct"]
                    for x in self.samples
                ),
        }

    def save(self, path):

        if not self.samples:
            return

        with open(
            path,
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=self.samples[0].keys(),
            )

            writer.writeheader()
            writer.writerows(
                self.samples
            )


# --------------------------------------------------
# Streamer for TTFT / ITL
# --------------------------------------------------

class TimingStreamer:

    def __init__(self):

        self.first_put = True
        self.timestamps = []

    def put(self, value):

        if self.first_put:
            self.first_put = False
            return

        torch.cuda.synchronize()

        now = time.perf_counter()

        for _ in range(
            value.numel()
        ):
            self.timestamps.append(
                now
            )

    def end(self):
        pass


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def append_jsonl(path, record):

    with open(
        path,
        "a",
        encoding="utf-8",
    ) as f:

        f.write(
            json.dumps(record)
            + "\n"
        )


def write_failure(record):

    path = FAILURE_DIR / (
        f"{args.model_name}_"
        f"{record.get('mode')}_"
        f"{int(time.time())}.txt"
    )

    with open(path, "w") as f:
        f.write(
            json.dumps(
                record,
                indent=2,
            )
        )


def cleanup():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    args.model_path,
    local_files_only=True,
)


BASE_TEXT = (
    "Large language model inference uses transformer "
    "layers, attention, key value caches, mixture of "
    "experts, and GPU kernels. "
)

BASE_IDS = tokenizer.encode(
    BASE_TEXT,
    add_special_tokens=False,
)


def make_input(
    context,
    batch=1,
):

    repeats = (
        context
        + len(BASE_IDS)
        - 1
    ) // len(BASE_IDS)

    ids = (
        BASE_IDS * repeats
    )[:context]

    input_ids = torch.tensor(
        [ids] * batch,
        dtype=torch.long,
        device="cuda:0",
    )

    attention_mask = torch.ones_like(
        input_ids
    )

    return (
        input_ids,
        attention_mask,
    )


# --------------------------------------------------
# Checkpoint disk size
# --------------------------------------------------

checkpoint_bytes = sum(
    p.stat().st_size
    for p in Path(
        args.model_path
    ).glob("*.safetensors")
)

checkpoint_gib = (
    checkpoint_bytes / 1024**3
)


# --------------------------------------------------
# GPU before load
# --------------------------------------------------

nvml_before_load = (
    nvml_memory_gib()
)


print()
print("=" * 70)
print("LOADING MODEL")
print("=" * 70)

print(
    "NVML before load:",
    f"{nvml_before_load:.3f} GiB"
)


load_start = time.perf_counter()


model = AutoModelForCausalLM.from_pretrained(
    args.model_path,

    torch_dtype="auto",

    # Force everything onto GPU 0.
    # Do not silently CPU-offload the model.
    device_map={"": 0},

    attn_implementation=FA3,

    local_files_only=True,
)


model.eval()

torch.cuda.synchronize()

load_sec = (
    time.perf_counter()
    - load_start
)


torch_alloc_after_load = (
    torch.cuda.memory_allocated()
    / 1024**3
)

torch_reserved_after_load = (
    torch.cuda.memory_reserved()
    / 1024**3
)

nvml_after_load = (
    nvml_memory_gib()
)


load_record = {
    "model":
        args.model_name,

    "checkpoint_gib":
        checkpoint_gib,

    "load_sec":
        load_sec,

    "nvml_before_load_gib":
        nvml_before_load,

    "nvml_after_load_gib":
        nvml_after_load,

    "torch_alloc_after_load_gib":
        torch_alloc_after_load,

    "torch_reserved_after_load_gib":
        torch_reserved_after_load,

    "gpu":
        torch.cuda.get_device_name(0),

    "attention_backend":
        FA3,
}


with open(
    RESULT_DIR
    / f"model_load_{args.model_name}.json",
    "w",
) as f:

    json.dump(
        load_record,
        f,
        indent=2,
    )


print(
    "Checkpoint:",
    f"{checkpoint_gib:.3f} GiB"
)

print(
    "Load time:",
    f"{load_sec:.3f} sec"
)

print(
    "NVML after load:",
    f"{nvml_after_load:.3f} GiB"
)

print(
    "Torch allocated:",
    f"{torch_alloc_after_load:.3f} GiB"
)


# --------------------------------------------------
# Warm up GPU/kernel paths
# --------------------------------------------------

print()
print("Running warmup...")


warm_ids, warm_mask = make_input(
    128,
    1,
)


with torch.inference_mode():

    warm_out = model.generate(
        input_ids=warm_ids,
        attention_mask=warm_mask,
        max_new_tokens=4,
        min_new_tokens=4,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )


del warm_out
del warm_ids
del warm_mask

cleanup()

print("Warmup complete.")


# --------------------------------------------------
# Predicted KV
# --------------------------------------------------

def predicted_kv_gib(
    context,
    batch,
):

    layer_types = getattr(
        model.config,
        "layer_types",
        None,
    )

    layers = (
        model.config.num_hidden_layers
    )

    if layer_types is None:
        layer_types = (
            ["full_attention"]
            * layers
        )

    sliding_window = getattr(
        model.config,
        "sliding_window",
        context,
    )

    effective_tokens = 0

    for layer_type in layer_types:

        if (
            "sliding"
            in layer_type
        ):
            effective_tokens += min(
                context,
                sliding_window,
            )

        else:
            effective_tokens += context


    # K + V
    kv = 2

    # assume BF16/FP16 K/V
    bytes_per_value = 2

    total = (
        batch
        * effective_tokens
        * model.config.num_key_value_heads
        * model.config.head_dim
        * kv
        * bytes_per_value
    )

    return total / 1024**3


# --------------------------------------------------
# Context mode
# --------------------------------------------------

def run_context_mode():

    output_file = (
        RESULT_DIR
        / f"context_sweep_{args.model_name}.jsonl"
    )


    for context in args.contexts:

        print()
        print("=" * 70)
        print(
            f"CONTEXT = {context}"
        )
        print("=" * 70)


        input_ids, attention_mask = (
            make_input(
                context,
                1,
            )
        )


        predicted_kv = (
            predicted_kv_gib(
                context,
                1,
            )
        )


        # ==========================================
        # PREFILL
        # ==========================================

        cleanup()

        torch.cuda.reset_peak_memory_stats()

        prefill_monitor = GPUMonitor()

        prefill_monitor.start()

        prefill_start = (
            time.perf_counter()
        )


        try:

            with torch.inference_mode():

                prefill_output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,

                    # Crucial for long contexts:
                    # don't allocate logits for
                    # every input position.
                    logits_to_keep=1,
                )


            torch.cuda.synchronize()

            prefill_sec = (
                time.perf_counter()
                - prefill_start
            )


            prefill_monitor_stats = (
                prefill_monitor.stop()
            )


            prefill_monitor.save(
                TELEMETRY_DIR
                / (
                    f"{args.model_name}_"
                    f"ctx{context}_"
                    f"prefill.csv"
                )
            )


            prefill_alloc = (
                torch.cuda.memory_allocated()
                / 1024**3
            )

            prefill_reserved = (
                torch.cuda.memory_reserved()
                / 1024**3
            )

            prefill_peak = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            prefill_nvml_current = (
                nvml_memory_gib()
            )


            cache_type = type(
                prefill_output.past_key_values
            ).__name__


            print(
                "Predicted KV:",
                f"{predicted_kv:.3f} GiB"
            )

            print(
                "Prefill:",
                f"{prefill_sec:.3f} sec"
            )

            print(
                "VRAM while cache alive:",
                f"{prefill_alloc:.3f} GiB"
            )

            print(
                "Prefill peak:",
                f"{prefill_peak:.3f} GiB"
            )


            del prefill_output

            cleanup()


        except torch.OutOfMemoryError as e:

            stats = (
                prefill_monitor.stop()
            )

            record = {
                "model":
                    args.model_name,

                "mode":
                    "context",

                "stage":
                    "prefill",

                "context":
                    context,

                "batch":
                    1,

                "status":
                    "OOM",

                "predicted_kv_gib":
                    predicted_kv,

                "nvml_at_failure_gib":
                    nvml_memory_gib(),

                "monitor_peak_gib":
                    stats["nvml_peak_gib"],

                "error":
                    str(e),
            }

            append_jsonl(
                output_file,
                record,
            )

            write_failure(
                record
            )

            print("OOM DURING PREFILL")
            print(e)

            break


        # ==========================================
        # GENERATION
        # ==========================================

        cleanup()

        torch.cuda.reset_peak_memory_stats()

        streamer = TimingStreamer()

        generation_monitor = GPUMonitor()

        generation_monitor.start()

        torch.cuda.synchronize()

        generation_start = (
            time.perf_counter()
        )


        try:

            with torch.inference_mode():

                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,

                    max_new_tokens=
                        args.output_tokens,

                    min_new_tokens=
                        args.output_tokens,

                    do_sample=False,

                    use_cache=True,

                    streamer=streamer,

                    pad_token_id=
                        tokenizer.pad_token_id,
                )


            torch.cuda.synchronize()

            generation_end = (
                time.perf_counter()
            )


            monitor_stats = (
                generation_monitor.stop()
            )


            generation_monitor.save(
                TELEMETRY_DIR
                / (
                    f"{args.model_name}_"
                    f"ctx{context}_"
                    f"generation.csv"
                )
            )


            e2e_sec = (
                generation_end
                - generation_start
            )


            timestamps = (
                streamer.timestamps
            )


            if timestamps:

                ttft_sec = (
                    timestamps[0]
                    - generation_start
                )

            else:
                ttft_sec = None


            itls = [
                timestamps[i]
                - timestamps[i - 1]

                for i in range(
                    1,
                    len(timestamps)
                )
            ]


            if itls:

                mean_itl_ms = (
                    statistics.mean(itls)
                    * 1000
                )

                decode_tps = (
                    1
                    / statistics.mean(itls)
                )

            else:

                mean_itl_ms = None
                decode_tps = None


            generated_tokens = (
                generated.shape[-1]
                - input_ids.shape[-1]
            )


            generation_peak = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )


            generation_alloc = (
                torch.cuda.memory_allocated()
                / 1024**3
            )


            generation_reserved = (
                torch.cuda.memory_reserved()
                / 1024**3
            )


            record = {
                "model":
                    args.model_name,

                "mode":
                    "context",

                "status":
                    "success",

                "context":
                    context,

                "batch":
                    1,

                "output_tokens":
                    generated_tokens,

                "predicted_kv_gib":
                    predicted_kv,

                "prefill_sec":
                    prefill_sec,

                "prefill_torch_alloc_gib":
                    prefill_alloc,

                "prefill_torch_reserved_gib":
                    prefill_reserved,

                "prefill_torch_peak_gib":
                    prefill_peak,

                "prefill_nvml_current_gib":
                    prefill_nvml_current,

                "prefill_nvml_peak_gib":
                    prefill_monitor_stats[
                        "nvml_peak_gib"
                    ],

                "prefill_gpu_util_avg_pct":
                    prefill_monitor_stats[
                        "gpu_util_avg_pct"
                    ],

                "prefill_gpu_util_max_pct":
                    prefill_monitor_stats[
                        "gpu_util_max_pct"
                    ],

                "cache_type":
                    cache_type,

                "ttft_sec":
                    ttft_sec,

                "e2e_sec":
                    e2e_sec,

                "mean_itl_ms":
                    mean_itl_ms,

                "decode_tokens_per_sec":
                    decode_tps,

                "generation_torch_alloc_gib":
                    generation_alloc,

                "generation_torch_reserved_gib":
                    generation_reserved,

                "generation_torch_peak_gib":
                    generation_peak,

                "generation_nvml_peak_gib":
                    monitor_stats[
                        "nvml_peak_gib"
                    ],

                "generation_gpu_util_avg_pct":
                    monitor_stats[
                        "gpu_util_avg_pct"
                    ],

                "generation_gpu_util_max_pct":
                    monitor_stats[
                        "gpu_util_max_pct"
                    ],
            }


            append_jsonl(
                output_file,
                record,
            )


            print(
                "TTFT:",
                f"{ttft_sec:.3f} sec"
            )

            print(
                "E2E:",
                f"{e2e_sec:.3f} sec"
            )

            print(
                "Decode:",
                f"{decode_tps:.2f} tok/s"
            )

            print(
                "Generation peak:",
                f"{generation_peak:.3f} GiB"
            )

            print(
                "NVML peak:",
                f"{monitor_stats['nvml_peak_gib']:.3f} GiB"
            )


            del generated

            cleanup()


        except torch.OutOfMemoryError as e:

            stats = (
                generation_monitor.stop()
            )

            record = {
                "model":
                    args.model_name,

                "mode":
                    "context",

                "stage":
                    "generation",

                "context":
                    context,

                "batch":
                    1,

                "status":
                    "OOM",

                "predicted_kv_gib":
                    predicted_kv,

                "nvml_at_failure_gib":
                    nvml_memory_gib(),

                "monitor_peak_gib":
                    stats["nvml_peak_gib"],

                "error":
                    str(e),
            }


            append_jsonl(
                output_file,
                record,
            )

            write_failure(
                record
            )

            print(
                "OOM DURING GENERATION"
            )

            print(e)

            break


        del input_ids
        del attention_mask

        cleanup()


# --------------------------------------------------
# Batch mode
# --------------------------------------------------

def run_batch_mode():

    output_file = (
        RESULT_DIR
        / (
            f"batch_saturation_"
            f"{args.model_name}_"
            f"ctx{args.context}.jsonl"
        )
    )


    for batch in args.batch_sizes:

        print()
        print("=" * 70)

        print(
            f"CONTEXT={args.context} "
            f"BATCH={batch}"
        )

        print("=" * 70)


        input_ids, attention_mask = (
            make_input(
                args.context,
                batch,
            )
        )


        predicted_kv = (
            predicted_kv_gib(
                args.context,
                batch,
            )
        )


        cleanup()

        before_nvml = (
            nvml_memory_gib()
        )


        torch.cuda.reset_peak_memory_stats()

        monitor = GPUMonitor()
        monitor.start()


        start = (
            time.perf_counter()
        )


        try:

            with torch.inference_mode():

                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,

                    max_new_tokens=
                        args.output_tokens,

                    min_new_tokens=
                        args.output_tokens,

                    do_sample=False,

                    use_cache=True,

                    pad_token_id=
                        tokenizer.pad_token_id,
                )


            torch.cuda.synchronize()

            e2e = (
                time.perf_counter()
                - start
            )


            stats = monitor.stop()


            monitor.save(
                TELEMETRY_DIR
                / (
                    f"{args.model_name}_"
                    f"ctx{args.context}_"
                    f"batch{batch}.csv"
                )
            )


            peak = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )


            total_output_tokens = (
                batch
                * args.output_tokens
            )


            record = {
                "model":
                    args.model_name,

                "mode":
                    "batch",

                "status":
                    "success",

                "context":
                    args.context,

                "batch":
                    batch,

                "output_tokens_per_sequence":
                    args.output_tokens,

                "total_output_tokens":
                    total_output_tokens,

                "predicted_kv_gib":
                    predicted_kv,

                "e2e_sec":
                    e2e,

                "aggregate_output_tps":
                    total_output_tokens / e2e,

                "torch_peak_gib":
                    peak,

                "nvml_before_gib":
                    before_nvml,

                "nvml_peak_gib":
                    stats[
                        "nvml_peak_gib"
                    ],

                "gpu_util_avg_pct":
                    stats[
                        "gpu_util_avg_pct"
                    ],

                "gpu_util_max_pct":
                    stats[
                        "gpu_util_max_pct"
                    ],
            }


            append_jsonl(
                output_file,
                record,
            )


            print(
                "Predicted KV:",
                f"{predicted_kv:.3f} GiB"
            )

            print(
                "E2E:",
                f"{e2e:.3f} sec"
            )

            print(
                "Peak:",
                f"{peak:.3f} GiB"
            )

            print(
                "Aggregate output rate:",
                f"{total_output_tokens / e2e:.2f} tok/s"
            )


            del generated

            cleanup()


        except torch.OutOfMemoryError as e:

            stats = monitor.stop()


            record = {
                "model":
                    args.model_name,

                "mode":
                    "batch",

                "status":
                    "OOM",

                "context":
                    args.context,

                "batch":
                    batch,

                "predicted_kv_gib":
                    predicted_kv,

                "nvml_before_gib":
                    before_nvml,

                "nvml_at_failure_gib":
                    nvml_memory_gib(),

                "monitor_peak_gib":
                    stats[
                        "nvml_peak_gib"
                    ],

                "error":
                    str(e),
            }


            append_jsonl(
                output_file,
                record,
            )


            write_failure(
                record
            )


            print()
            print("INTENTIONAL OOM FOUND")
            print(e)

            break


        del input_ids
        del attention_mask

        cleanup()


if args.mode == "context":
    run_context_mode()

else:
    run_batch_mode()
