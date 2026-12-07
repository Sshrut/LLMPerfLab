import json
import os
import threading
import time
import traceback

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/workspace/week5-bad-server/models/gpt-oss-20b",
)

FA3 = "kernels-community/vllm-flash-attn3"

app = FastAPI()

counter_lock = threading.Lock()
active_generate_calls = 0
max_active_generate_calls = 0


def log_event(data):
    data["timestamp"] = time.time()
    print(json.dumps(data), flush=True)


print("Loading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)


print("Loading model...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map={"": 0},
    attn_implementation=FA3,
    local_files_only=True,
)

model.eval()

print("MODEL READY", flush=True)


class RequestBody(BaseModel):
    request_id: int
    prompt: str
    max_new_tokens: int = 64


def generate_text(
    request_id,
    prompt,
    max_new_tokens,
    endpoint,
):
    global active_generate_calls
    global max_active_generate_calls

    thread_id = threading.get_ident()

    with counter_lock:
        active_generate_calls += 1

        max_active_generate_calls = max(
            max_active_generate_calls,
            active_generate_calls,
        )

        active_now = active_generate_calls
        max_active = max_active_generate_calls

    log_event({
        "event": "generate_start",
        "request_id": request_id,
        "endpoint": endpoint,
        "thread_id": thread_id,
        "active_generate_calls": active_now,
        "max_active_generate_calls": max_active,
    })

    start = time.perf_counter()

    try:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda:0")

        input_tokens = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        elapsed = time.perf_counter() - start

        generated_tokens = (
            output.shape[-1]
            - input_tokens
        )

        result = {
            "request_id": request_id,
            "status": "success",
            "endpoint": endpoint,
            "thread_id": thread_id,
            "input_tokens": input_tokens,
            "generated_tokens": generated_tokens,
            "generate_elapsed_sec": elapsed,
        }

        log_event({
            "event": "generate_end",
            **result,
        })

        return result

    except Exception as e:
        elapsed = time.perf_counter() - start

        log_event({
            "event": "generate_error",
            "request_id": request_id,
            "endpoint": endpoint,
            "thread_id": thread_id,
            "generate_elapsed_sec": elapsed,
            "error_type": type(e).__name__,
            "error": str(e),
        })

        traceback.print_exc()

        raise

    finally:
        with counter_lock:
            active_generate_calls -= 1
            active_now = active_generate_calls

        log_event({
            "event": "generate_cleanup",
            "request_id": request_id,
            "endpoint": endpoint,
            "thread_id": thread_id,
            "active_generate_calls": active_now,
        })


# --------------------------------------------------
# Experiment A
#
# This is intentionally bad.
# async def calls blocking model.generate() directly.
# --------------------------------------------------

@app.post("/generate-async-blocking")
async def generate_async_blocking(body: RequestBody):
    return generate_text(
        body.request_id,
        body.prompt,
        body.max_new_tokens,
        "async-blocking",
    )


# --------------------------------------------------
# Experiment B
#
# FastAPI runs sync endpoints through its threadpool.
# Several generate() calls may now exist concurrently,
# but they are still NOT one model batch.
# --------------------------------------------------

@app.post("/generate-threaded")
def generate_threaded(body: RequestBody):
    return generate_text(
        body.request_id,
        body.prompt,
        body.max_new_tokens,
        "threaded",
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "active_generate_calls": active_generate_calls,
        "max_active_generate_calls": max_active_generate_calls,
    }
