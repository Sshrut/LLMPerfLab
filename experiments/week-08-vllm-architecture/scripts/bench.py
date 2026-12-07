#!/usr/bin/env python3

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from transformers import AutoTokenizer


MODEL = os.environ.get(
    "MODEL",
    "openai/gpt-oss-20b",
)

BASE_URL = os.environ.get(
    "VLLM_URL",
    "http://127.0.0.1:8000",
)

HF_HOME = os.environ.get(
    "HF_HOME",
    "/workspace/hf_cache",
)


def pct(xs, p):
    if not xs:
        return None

    ys = sorted(xs)

    if len(ys) == 1:
        return ys[0]

    pos = (len(ys) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)

    if lo == hi:
        return ys[lo]

    return ys[lo] + (ys[hi] - ys[lo]) * (pos - lo)


def exact_ids(tokenizer, n, seed):
    base = tokenizer.encode(
        seed,
        add_special_tokens=False,
    )

    if not base:
        raise RuntimeError(
            "Tokenizer produced no tokens"
        )

    reps = (n + len(base) - 1) // len(base)

    return (base * reps)[:n]


def unique_prompt(tokenizer, n, request_id):
    seed = (
        f"request {request_id} "
        f"gpu scheduling kv cache continuous batching "
        f"paged attention memory management inference serving "
        f"request {request_id} distinct workload marker "
    )

    return exact_ids(
        tokenizer,
        n,
        seed,
    )


async def one_request(
    client,
    tokenizer,
    spec,
    shared_prefix=None,
):
    delay_s = float(
        spec.get("delay_s", 0)
    )

    if delay_s > 0:
        await asyncio.sleep(delay_s)

    request_id = spec["request_id"]

    prompt_tokens = int(
        spec["prompt_tokens"]
    )

    output_tokens = int(
        spec["output_tokens"]
    )

    if shared_prefix is not None:

        suffix_tokens = (
            prompt_tokens
            - len(shared_prefix)
        )

        if suffix_tokens < 0:
            raise ValueError(
                "prompt smaller than shared prefix"
            )

        prompt_ids = (
            shared_prefix
            + exact_ids(
                tokenizer,
                suffix_tokens,
                (
                    f"unique suffix {request_id} "
                    f"{request_id} {request_id} "
                    f"inference experiment "
                ),
            )
        )

    else:

        prompt_ids = unique_prompt(
            tokenizer,
            prompt_tokens,
            request_id,
        )

    payload = {
        "model": MODEL,
        "prompt": prompt_ids,
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
        "ignore_eos": True,
        "add_special_tokens": False,
        "seed": (
            12345
            + int(spec.get("ordinal", 0))
        ),
    }

    start_epoch = time.time()
    start_perf = time.perf_counter()

    first_perf = None
    first_epoch = None
    last_epoch = None

    chunk_times_epoch = []
    output_parts = []

    usage = None
    status = None
    error = None

    response_headers = {}

    try:

        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/completions",
            json=payload,
            timeout=httpx.Timeout(
                900.0,
                connect=30.0,
            ),
        ) as resp:

            status = resp.status_code

            response_headers = {
                "x-request-id":
                    resp.headers.get(
                        "x-request-id"
                    ),
            }

            if resp.status_code != 200:

                body = await resp.aread()

                error = body.decode(
                    "utf-8",
                    errors="replace",
                )[:4000]

            else:

                async for line in resp.aiter_lines():

                    if (
                        not line
                        or not line.startswith("data:")
                    ):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        break

                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if obj.get("usage"):
                        usage = obj["usage"]

                    choices = (
                        obj.get("choices")
                        or []
                    )

                    if choices:

                        text = (
                            choices[0].get("text")
                            or ""
                        )

                        if text:

                            now_perf = (
                                time.perf_counter()
                            )

                            now_epoch = (
                                time.time()
                            )

                            if first_perf is None:
                                first_perf = now_perf
                                first_epoch = now_epoch

                            last_epoch = now_epoch

                            chunk_times_epoch.append(
                                now_epoch
                            )

                            output_parts.append(
                                text
                            )

    except Exception as exc:

        error = (
            f"{type(exc).__name__}: "
            f"{exc}"
        )

    end_perf = time.perf_counter()
    end_epoch = time.time()

    text_out = "".join(
        output_parts
    )

    if usage:

        actual_prompt_tokens = (
            usage.get("prompt_tokens")
        )

        actual_output_tokens = (
            usage.get("completion_tokens")
        )

    else:

        actual_prompt_tokens = (
            len(prompt_ids)
        )

        if text_out:

            actual_output_tokens = len(
                tokenizer.encode(
                    text_out,
                    add_special_tokens=False,
                )
            )

        else:

            actual_output_tokens = 0

    itls = [
        b - a
        for a, b
        in zip(
            chunk_times_epoch,
            chunk_times_epoch[1:],
        )
    ]

    return {

        "request_id":
            request_id,

        "delay_s":
            delay_s,

        "request_sent_iso":
            datetime.fromtimestamp(
                start_epoch,
                timezone.utc,
            ).isoformat(),

        "request_sent_epoch":
            start_epoch,

        "first_token_epoch":
            first_epoch,

        "last_token_epoch":
            last_epoch,

        "request_done_epoch":
            end_epoch,

        "prompt_tokens_requested":
            len(prompt_ids),

        "output_tokens_requested":
            output_tokens,

        "prompt_tokens_actual":
            actual_prompt_tokens,

        "output_tokens_actual":
            actual_output_tokens,

        "ttft_sec":
            (
                None
                if first_perf is None
                else first_perf - start_perf
            ),

        "e2e_sec":
            end_perf - start_perf,

        "stream_chunks":
            len(chunk_times_epoch),

        "mean_chunk_itl_sec":
            (
                statistics.mean(itls)
                if itls
                else None
            ),

        "p95_chunk_itl_sec":
            (
                pct(itls, 0.95)
                if itls
                else None
            ),

        "stream_chunk_times_epoch":
            chunk_times_epoch,

        "http_status":
            status,

        "error":
            error,

        "response_headers":
            response_headers,

        "output_chars":
            len(text_out),
    }


def build_specs(args):

    if args.scenario == "smoke":

        return [{
            "request_id": "smoke-0",
            "ordinal": 0,
            "delay_s": 0,
            "prompt_tokens": 128,
            "output_tokens": 32,
        }], False, None

    if args.scenario == "continuous":

        specs = [

            {
                "request_id": "A",
                "ordinal": 0,
                "delay_s": 0.0,
                "prompt_tokens": 1024,
                "output_tokens": 1200,
            },

            {
                "request_id": "B",
                "ordinal": 1,
                "delay_s": 1.0,
                "prompt_tokens": 1024,
                "output_tokens": 256,
            },

            {
                "request_id": "C",
                "ordinal": 2,
                "delay_s": 2.0,
                "prompt_tokens": 1024,
                "output_tokens": 256,
            },

            {
                "request_id": "D",
                "ordinal": 3,
                "delay_s": 3.0,
                "prompt_tokens": 1024,
                "output_tokens": 256,
            },
        ]

        return specs, False, None

    if args.scenario == "kv_single":

        specs = [{
            "request_id":
                f"kv-{args.prompt_tokens}",

            "ordinal": 0,
            "delay_s": 0,

            "prompt_tokens":
                args.prompt_tokens,

            "output_tokens": 512,
        }]

        return specs, False, None

    if args.scenario == "kv_mix":

        lens = [
            2048,
            8192,
            16384,
            32768,
        ]

        specs = [

            {
                "request_id": f"kv-{n}",
                "ordinal": i,
                "delay_s": 0,
                "prompt_tokens": n,
                "output_tokens": 512,
            }

            for i, n
            in enumerate(lens)
        ]

        return specs, False, None

    if args.scenario == "chunked":

        specs = [

            {
                "request_id": "decode-A",
                "ordinal": 0,
                "delay_s": 0.0,
                "prompt_tokens": 512,
                "output_tokens": 1600,
            },

            {
                "request_id":
                    "long-prefill-B",

                "ordinal": 1,
                "delay_s": 1.0,

                "prompt_tokens":
                    24576,

                "output_tokens": 64,
            },
        ]

        return specs, False, None

    if args.scenario == "prefix":

        common = (
            args.shared_prefix_tokens
        )

        total = (
            common
            + args.unique_suffix_tokens
        )

        specs = [

            {
                "request_id":
                    f"prefix-{i}",

                "ordinal": i,
                "delay_s": 0,

                "prompt_tokens":
                    total,

                "output_tokens":
                    64,
            }

            for i in range(4)
        ]

        return specs, True, common

    if args.scenario == "pressure":

        specs = [

            {
                "request_id":
                    f"pressure-{i:02d}",

                "ordinal": i,

                "delay_s": 0,

                "prompt_tokens":
                    4096,

                "output_tokens":
                    3584,
            }

            for i
            in range(args.requests)
        ]

        return specs, False, None

    raise ValueError(
        args.scenario
    )


async def main_async(args):

    out = Path(args.out)

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL,
            cache_dir=HF_HOME,
        )
    )

    specs, sequential, common_len = (
        build_specs(args)
    )

    shared_prefix = None

    if common_len:

        shared_prefix = exact_ids(
            tokenizer,
            common_len,
            (
                "shared prefix for automatic "
                "prefix caching experiment "
                "gpu inference systems "
            ),
        )

    run_start = time.time()

    limits = httpx.Limits(
        max_connections=128,
        max_keepalive_connections=128,
    )

    async with httpx.AsyncClient(
        limits=limits
    ) as client:

        if sequential:

            results = []

            for spec in specs:

                results.append(
                    await one_request(
                        client,
                        tokenizer,
                        spec,
                        shared_prefix=shared_prefix,
                    )
                )

        else:

            tasks = [

                asyncio.create_task(
                    one_request(
                        client,
                        tokenizer,
                        spec,
                        shared_prefix=
                            shared_prefix,
                    )
                )

                for spec in specs
            ]

            results = await asyncio.gather(
                *tasks
            )

    run_end = time.time()

    with out.open("w") as f:

        for r in results:
            f.write(
                json.dumps(r)
                + "\n"
            )

    ok = [
        r
        for r in results
        if (
            r["http_status"] == 200
            and not r["error"]
        )
    ]

    ttfts = [
        r["ttft_sec"]
        for r in ok
        if r["ttft_sec"] is not None
    ]

    e2es = [
        r["e2e_sec"]
        for r in ok
    ]

    out_tokens = sum(
        int(
            r["output_tokens_actual"]
            or 0
        )
        for r in ok
    )

    summary = {

        "scenario":
            args.scenario,

        "started_epoch":
            run_start,

        "ended_epoch":
            run_end,

        "wall_sec":
            run_end - run_start,

        "requests":
            len(results),

        "successful":
            len(ok),

        "failed":
            len(results) - len(ok),

        "status_counts":
            {},

        "total_output_tokens":
            out_tokens,

        "aggregate_output_tps":
            (
                out_tokens /
                (run_end - run_start)
                if run_end > run_start
                else None
            ),

        "mean_ttft_sec":
            (
                statistics.mean(ttfts)
                if ttfts
                else None
            ),

        "p95_ttft_sec":
            (
                pct(ttfts, 0.95)
                if ttfts
                else None
            ),

        "mean_e2e_sec":
            (
                statistics.mean(e2es)
                if e2es
                else None
            ),

        "p95_e2e_sec":
            (
                pct(e2es, 0.95)
                if e2es
                else None
            ),
    }

    for r in results:

        k = str(
            r["http_status"]
        )

        summary["status_counts"][k] = (
            summary["status_counts"].get(
                k,
                0,
            )
            + 1
        )

    summary_path = Path(
        str(out)
        + ".summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--scenario",
        required=True,
        choices=[
            "smoke",
            "continuous",
            "kv_single",
            "kv_mix",
            "chunked",
            "prefix",
            "pressure",
        ],
    )

    p.add_argument(
        "--out",
        required=True,
    )

    p.add_argument(
        "--prompt-tokens",
        type=int,
        default=2048,
    )

    p.add_argument(
        "--requests",
        type=int,
        default=8,
    )

    p.add_argument(
        "--shared-prefix-tokens",
        type=int,
        default=8192,
    )

    p.add_argument(
        "--unique-suffix-tokens",
        type=int,
        default=256,
    )

    args = p.parse_args()

    asyncio.run(
        main_async(args)
    )


if __name__ == "__main__":
    main()
