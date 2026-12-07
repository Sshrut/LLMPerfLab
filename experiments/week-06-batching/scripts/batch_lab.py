import csv
import gc
import json
import statistics
import threading
import time
from pathlib import Path

import torch

from pynvml import (
    nvmlInit,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetUtilizationRates,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)


ROOT = Path("/workspace/week6-batching")

MODEL_PATH = (
    ROOT
    / "models"
    / "gpt-oss-20b"
)

RESULTS = ROOT / "results"
TELEMETRY = ROOT / "telemetry"
FAILURES = ROOT / "failures"

RESULTS.mkdir(exist_ok=True)
TELEMETRY.mkdir(exist_ok=True)
FAILURES.mkdir(exist_ok=True)


FA3 = "kernels-community/vllm-flash-attn3"

CONTEXT = 2048
OUTPUT_TOKENS = 64

BATCH_SIZES = [
    1,
    2,
    4,
    8,
]


# ==================================================
# GPU monitoring
# ==================================================

nvmlInit()

NVML_HANDLE = (
    nvmlDeviceGetHandleByIndex(0)
)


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
                        mem.used
                        / 1024**3,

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


# ==================================================
# Utilities
# ==================================================

def cleanup():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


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


# ==================================================
# Model
# ==================================================

print("=" * 70)
print("LOADING TOKENIZER")
print("=" * 70)


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)


PAD_ID = tokenizer.pad_token_id

if PAD_ID is None:
    PAD_ID = tokenizer.eos_token_id

if PAD_ID is None:
    PAD_ID = 0


print()
print("=" * 70)
print("LOADING GPT-OSS-20B")
print("=" * 70)


load_start = time.perf_counter()


model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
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


print(
    f"Model loaded in {load_sec:.3f} sec"
)


# ==================================================
# Exact synthetic context
# ==================================================

BASE_TEXT = (
    "Large language model inference uses "
    "attention, KV caches, GPU kernels, "
    "batching, scheduling, and memory. "
)


BASE_IDS = tokenizer.encode(
    BASE_TEXT,
    add_special_tokens=False,
)


def make_input(
    context,
    batch,
):

    repeats = (
        context
        + len(BASE_IDS)
        - 1
    ) // len(BASE_IDS)

    ids = (
        BASE_IDS
        * repeats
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


# ==================================================
# Warmup
# ==================================================

print()
print("=" * 70)
print("WARMUP")
print("=" * 70)


warm_ids, warm_mask = make_input(
    128,
    1,
)


with torch.inference_mode():

    warm_output = model.generate(
        input_ids=warm_ids,
        attention_mask=warm_mask,

        max_new_tokens=8,
        min_new_tokens=8,

        do_sample=False,
        use_cache=True,

        pad_token_id=PAD_ID,
    )


torch.cuda.synchronize()


del warm_output
del warm_ids
del warm_mask

cleanup()


print("Warmup complete.")


# ==================================================
# EXPERIMENT A
#
# Sequential individual requests
# vs
# one real static batch
# ==================================================

print()
print("=" * 70)
print("EXPERIMENT A")
print("INDIVIDUAL VS STATIC BATCH")
print("=" * 70)


A_RESULTS = (
    RESULTS
    / "batch_scaling.jsonl"
)


for n in BATCH_SIZES:

    # ----------------------------------------------
    # A1. Sequential individual execution
    # ----------------------------------------------

    print()
    print(
        f"Sequential individual: N={n}"
    )


    cleanup()

    torch.cuda.reset_peak_memory_stats()


    monitor = GPUMonitor()
    monitor.start()


    per_request_secs = []


    torch.cuda.synchronize()

    wall_start = time.perf_counter()


    try:

        for request_id in range(n):

            input_ids, attention_mask = (
                make_input(
                    CONTEXT,
                    1,
                )
            )


            torch.cuda.synchronize()

            request_start = (
                time.perf_counter()
            )


            with torch.inference_mode():

                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=
                        attention_mask,

                    max_new_tokens=
                        OUTPUT_TOKENS,

                    min_new_tokens=
                        OUTPUT_TOKENS,

                    do_sample=False,
                    use_cache=True,

                    pad_token_id=PAD_ID,
                )


            torch.cuda.synchronize()


            request_sec = (
                time.perf_counter()
                - request_start
            )


            per_request_secs.append(
                request_sec
            )


            del output
            del input_ids
            del attention_mask


        torch.cuda.synchronize()


        wall_sec = (
            time.perf_counter()
            - wall_start
        )


        monitor.stop()


        telemetry_name = (
            f"individual_n{n}.csv"
        )


        monitor.save(
            TELEMETRY
            / telemetry_name
        )


        gpu = monitor.summary()


        peak_alloc = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )


        peak_reserved = (
            torch.cuda.max_memory_reserved()
            / 1024**3
        )


        total_output_tokens = (
            n
            * OUTPUT_TOKENS
        )


        record = {
            "experiment":
                "A",

            "mode":
                "sequential_individual",

            "n":
                n,

            "context":
                CONTEXT,

            "output_tokens_per_request":
                OUTPUT_TOKENS,

            "total_output_tokens":
                total_output_tokens,

            "wall_sec":
                wall_sec,

            "per_request_secs":
                per_request_secs,

            "mean_request_sec":
                statistics.mean(
                    per_request_secs
                ),

            "aggregate_output_tps":
                total_output_tokens
                / wall_sec,

            "torch_peak_alloc_gib":
                peak_alloc,

            "torch_peak_reserved_gib":
                peak_reserved,

            **gpu,
        }


        append_jsonl(
            A_RESULTS,
            record,
        )


        print(
            json.dumps(
                record,
                indent=2,
            )
        )


    except Exception as e:

        monitor.stop()

        failure = {
            "experiment":
                "A",

            "mode":
                "sequential_individual",

            "n":
                n,

            "error_type":
                type(e).__name__,

            "error":
                str(e),
        }


        append_jsonl(
            A_RESULTS,
            failure,
        )


        with open(
            FAILURES
            / f"individual_n{n}.json",
            "w",
        ) as f:

            json.dump(
                failure,
                f,
                indent=2,
            )


        raise


    cleanup()


    # ----------------------------------------------
    # A2. One real batch
    # ----------------------------------------------

    print()
    print(
        f"Static batch: batch={n}"
    )


    input_ids, attention_mask = (
        make_input(
            CONTEXT,
            n,
        )
    )


    cleanup()

    torch.cuda.reset_peak_memory_stats()


    monitor = GPUMonitor()
    monitor.start()


    torch.cuda.synchronize()

    start = time.perf_counter()


    try:

        with torch.inference_mode():

            output = model.generate(
                input_ids=input_ids,
                attention_mask=
                    attention_mask,

                max_new_tokens=
                    OUTPUT_TOKENS,

                min_new_tokens=
                    OUTPUT_TOKENS,

                do_sample=False,
                use_cache=True,

                pad_token_id=PAD_ID,
            )


        torch.cuda.synchronize()


        wall_sec = (
            time.perf_counter()
            - start
        )


        monitor.stop()


        telemetry_name = (
            f"batch_n{n}.csv"
        )


        monitor.save(
            TELEMETRY
            / telemetry_name
        )


        gpu = monitor.summary()


        peak_alloc = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )


        peak_reserved = (
            torch.cuda.max_memory_reserved()
            / 1024**3
        )


        total_output_tokens = (
            n
            * OUTPUT_TOKENS
        )


        record = {
            "experiment":
                "A",

            "mode":
                "static_batch",

            "n":
                n,

            "context":
                CONTEXT,

            "output_tokens_per_request":
                OUTPUT_TOKENS,

            "total_output_tokens":
                total_output_tokens,

            "wall_sec":
                wall_sec,

            "equivalent_request_latency_sec":
                wall_sec,

            "aggregate_output_tps":
                total_output_tokens
                / wall_sec,

            "torch_peak_alloc_gib":
                peak_alloc,

            "torch_peak_reserved_gib":
                peak_reserved,

            **gpu,
        }


        append_jsonl(
            A_RESULTS,
            record,
        )


        print(
            json.dumps(
                record,
                indent=2,
            )
        )


        del output
        del input_ids
        del attention_mask


    except Exception as e:

        monitor.stop()

        failure = {
            "experiment":
                "A",

            "mode":
                "static_batch",

            "n":
                n,

            "error_type":
                type(e).__name__,

            "error":
                str(e),
        }


        append_jsonl(
            A_RESULTS,
            failure,
        )


        with open(
            FAILURES
            / f"batch_n{n}.json",
            "w",
        ) as f:

            json.dump(
                failure,
                f,
                indent=2,
            )


        raise


    cleanup()


# ==================================================
# EXPERIMENT B
#
# Uneven output lengths.
#
# A = 20
# B = 100
# C = 500
# D = 1000
#
# Custom stopping criteria stops each ROW
# independently, but generate() continues operating
# with the same overall batch until the longest
# sequence finishes.
# ==================================================

print()
print("=" * 70)
print("EXPERIMENT B")
print("UNEVEN STATIC BATCH")
print("=" * 70)


BUDGETS = [
    20,
    100,
    500,
    1000,
]


UNEVEN_CONTEXT = 512


class PerSequenceBudget(
    StoppingCriteria
):

    def __init__(
        self,
        start_length,
        budgets,
    ):

        super().__init__()

        self.start_length = (
            start_length
        )

        self.budgets = torch.tensor(
            budgets,
            dtype=torch.long,
        )

        self.start_time = None

        self.finish_times = [
            None
            for _ in budgets
        ]

    def begin(self):

        self.start_time = (
            time.perf_counter()
        )

    def __call__(
        self,
        input_ids,
        scores,
        **kwargs,
    ):

        generated = (
            input_ids.shape[-1]
            - self.start_length
        )


        budget_tensor = (
            self.budgets.to(
                input_ids.device
            )
        )


        finished = (
            generated
            >= budget_tensor
        )


        if self.start_time is not None:

            now = (
                time.perf_counter()
                - self.start_time
            )


            finished_cpu = (
                finished
                .detach()
                .cpu()
                .tolist()
            )


            for i, done in enumerate(
                finished_cpu
            ):

                if (
                    done
                    and
                    self.finish_times[i]
                    is None
                ):

                    self.finish_times[i] = (
                        now
                    )


        return finished


input_ids, attention_mask = (
    make_input(
        UNEVEN_CONTEXT,
        len(BUDGETS),
    )
)


criterion = PerSequenceBudget(
    start_length=UNEVEN_CONTEXT,
    budgets=BUDGETS,
)


criteria = StoppingCriteriaList(
    [criterion]
)


cleanup()

torch.cuda.reset_peak_memory_stats()


monitor = GPUMonitor()
monitor.start()


torch.cuda.synchronize()


criterion.begin()

start = time.perf_counter()


try:

    with torch.inference_mode():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=
                attention_mask,

            max_new_tokens=
                max(BUDGETS),

            min_new_tokens=
                max(BUDGETS),

            do_sample=False,
            use_cache=True,

            stopping_criteria=
                criteria,

            pad_token_id=
                PAD_ID,
        )


    torch.cuda.synchronize()


    wall_sec = (
        time.perf_counter()
        - start
    )


    monitor.stop()


    monitor.save(
        TELEMETRY
        / "uneven_static_batch.csv"
    )


    gpu = monitor.summary()


    peak_alloc = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )


    total_slots = (
        len(BUDGETS)
        * max(BUDGETS)
    )


    useful_tokens = (
        sum(BUDGETS)
    )


    wasted_slots = (
        total_slots
        - useful_tokens
    )


    useful_fraction = (
        useful_tokens
        / total_slots
    )


    record = {
        "experiment":
            "B",

        "mode":
            "uneven_static_batch",

        "context":
            UNEVEN_CONTEXT,

        "budgets":
            BUDGETS,

        "finish_times_sec":
            criterion.finish_times,

        "batch_return_sec":
            wall_sec,

        "useful_output_tokens":
            useful_tokens,

        "total_decode_slots":
            total_slots,

        "wasted_decode_slots":
            wasted_slots,

        "useful_slot_fraction":
            useful_fraction,

        "torch_peak_alloc_gib":
            peak_alloc,

        **gpu,
    }


    with open(
        RESULTS
        / "uneven_static_batch.json",
        "w",
    ) as f:

        json.dump(
            record,
            f,
            indent=2,
        )


    print(
        json.dumps(
            record,
            indent=2,
        )
    )


    del output
    del input_ids
    del attention_mask


except Exception as e:

    monitor.stop()

    failure = {
        "experiment":
            "B",

        "error_type":
            type(e).__name__,

        "error":
            str(e),
    }


    with open(
        FAILURES
        / "uneven_static_batch.json",
        "w",
    ) as f:

        json.dump(
            failure,
            f,
            indent=2,
        )


    raise


cleanup()


print()
print("=" * 70)
print("GPU EXPERIMENTS COMPLETE")
print("=" * 70)
