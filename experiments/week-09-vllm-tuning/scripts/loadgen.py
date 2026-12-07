#!/usr/bin/env python3

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import time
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


def percentile(values, p):

    if not values:
        return None

    xs = sorted(values)

    if len(xs) == 1:
        return xs[0]

    pos = (len(xs) - 1) * p

    lo = math.floor(pos)
    hi = math.ceil(pos)

    if lo == hi:
        return xs[lo]

    return xs[lo] + (
        xs[hi] - xs[lo]
    ) * (pos - lo)


def exact_ids(tokenizer, n, seed):

    ids = tokenizer.encode(
        seed,
        add_special_tokens=False,
    )

    if not ids:
        raise RuntimeError("empty tokenization")

    reps = (n + len(ids) - 1) // len(ids)

    return (ids * reps)[:n]


def make_prompt(tokenizer, n, rid):

    return exact_ids(
        tokenizer,
        n,
        (
            f"request {rid} unique workload marker "
            f"gpu inference scheduler kv cache tuning "
            f"continuous batching performance request {rid} "
        ),
    )


def parse_lengths(value):

    return [
        int(x.strip())
        for x in value.split(",")
        if x.strip()
    ]


def build_arrival_offsets(n, request_rate, seed):

    if request_rate == "inf":
        return [0.0] * n

    rate = float(request_rate)

    if rate <= 0:
        raise ValueError("request rate must be > 0")

    rng = random.Random(seed)

    offsets = [0.0]
    current = 0.0

    for _ in range(1, n):

        current += rng.expovariate(rate)

        offsets.append(current)

    return offsets


async def do_request(
    client,
    tokenizer,
    semaphore,
    rid,
    input_tokens,
    output_tokens,
    offset,
    benchmark_start,
):

    await asyncio.sleep(
        max(
            0.0,
            benchmark_start
            + offset
            - time.perf_counter(),
        )
    )

    scheduled_epoch = time.time()

    wait_start = time.perf_counter()

    async with semaphore:

        send_perf = time.perf_counter()
        send_epoch = time.time()

        client_queue_sec = (
            send_perf - wait_start
        )

        prompt = make_prompt(
            tokenizer,
            input_tokens,
            rid,
        )

        payload = {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": output_tokens,
            "min_tokens": output_tokens,
            "temperature": 0,
            "stream": True,
            "ignore_eos": True,
            "add_special_tokens": False,
            "seed": 10000 + rid,
        }

        first_perf = None
        first_epoch = None

        chunk_times = []

        status = None
        error = None

        actual_output_tokens = 0

        try:

            async with client.stream(
                "POST",
                f"{BASE_URL}/v1/completions",
                json=payload,
                timeout=httpx.Timeout(
                    1200.0,
                    connect=30.0,
                ),
            ) as resp:

                status = resp.status_code

                if status != 200:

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

                        choices = obj.get("choices") or []

                        if not choices:
                            continue

                        txt = choices[0].get("text") or ""

                        if txt:

                            now = time.perf_counter()

                            if first_perf is None:
                                first_perf = now
                                first_epoch = time.time()

                            chunk_times.append(now)

                    actual_output_tokens = output_tokens

        except Exception as exc:

            error = (
                f"{type(exc).__name__}: {exc}"
            )

        end_perf = time.perf_counter()
        end_epoch = time.time()

        itls = [
            b - a
            for a, b in zip(
                chunk_times,
                chunk_times[1:],
            )
        ]

        return {
            "request_id": rid,
            "scheduled_offset_sec": offset,
            "scheduled_epoch": scheduled_epoch,
            "send_epoch": send_epoch,
            "first_token_epoch": first_epoch,
            "done_epoch": end_epoch,
            "input_tokens": input_tokens,
            "output_tokens_requested": output_tokens,
            "output_tokens_actual": actual_output_tokens,
            "client_queue_sec": client_queue_sec,
            "ttft_sec": (
                first_perf - send_perf
                if first_perf is not None
                else None
            ),
            "e2e_sec": end_perf - send_perf,
            "mean_itl_sec": (
                statistics.mean(itls)
                if itls
                else None
            ),
            "p95_itl_sec": (
                percentile(itls, 0.95)
                if itls
                else None
            ),
            "max_itl_sec": (
                max(itls)
                if itls
                else None
            ),
            "http_status": status,
            "error": error,
        }


async def main_async(args):

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        cache_dir=HF_HOME,
    )

    input_lengths = parse_lengths(
        args.input_tokens
    )

    offsets = build_arrival_offsets(
        args.requests,
        args.request_rate,
        args.seed,
    )

    max_concurrency = (
        args.max_client_concurrency
        if args.max_client_concurrency > 0
        else args.requests
    )

    semaphore = asyncio.Semaphore(
        max_concurrency
    )

    limits = httpx.Limits(
        max_connections=max(
            128,
            max_concurrency + 10,
        ),
        max_keepalive_connections=max(
            128,
            max_concurrency + 10,
        ),
    )

    benchmark_perf = time.perf_counter()
    benchmark_epoch = time.time()

    async with httpx.AsyncClient(
        limits=limits
    ) as client:

        tasks = []

        for i in range(args.requests):

            input_tokens = input_lengths[
                i % len(input_lengths)
            ]

            tasks.append(
                asyncio.create_task(
                    do_request(
                        client=client,
                        tokenizer=tokenizer,
                        semaphore=semaphore,
                        rid=i,
                        input_tokens=input_tokens,
                        output_tokens=args.output_tokens,
                        offset=offsets[i],
                        benchmark_start=benchmark_perf,
                    )
                )
            )

        results = await asyncio.gather(*tasks)

    benchmark_end = time.time()

    out = Path(args.out)

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with out.open("w") as f:

        for r in results:
            f.write(json.dumps(r) + "\n")

    successes = [
        r
        for r in results
        if (
            r["http_status"] == 200
            and not r["error"]
        )
    ]

    failures = [
        r
        for r in results
        if r not in successes
    ]

    ttft = [
        r["ttft_sec"]
        for r in successes
        if r["ttft_sec"] is not None
    ]

    e2e = [
        r["e2e_sec"]
        for r in successes
    ]

    itl = [
        r["mean_itl_sec"]
        for r in successes
        if r["mean_itl_sec"] is not None
    ]

    status_counts = {}

    for r in results:

        key = str(r["http_status"])

        status_counts[key] = (
            status_counts.get(key, 0) + 1
        )

    wall = benchmark_end - benchmark_epoch

    output_total = sum(
        r["output_tokens_actual"]
        for r in successes
    )

    summary = {
        "requests": args.requests,
        "input_tokens_pattern": input_lengths,
        "output_tokens": args.output_tokens,
        "requested_request_rate": args.request_rate,
        "max_client_concurrency": max_concurrency,
        "successful": len(successes),
        "failed": len(failures),
        "status_counts": status_counts,
        "wall_sec": wall,
        "completed_requests_per_sec": (
            len(successes) / wall
            if wall > 0
            else None
        ),
        "aggregate_output_tps": (
            output_total / wall
            if wall > 0
            else None
        ),
        "ttft_p50_sec": percentile(ttft, 0.50),
        "ttft_p95_sec": percentile(ttft, 0.95),
        "ttft_p99_sec": percentile(ttft, 0.99),
        "e2e_p50_sec": percentile(e2e, 0.50),
        "e2e_p95_sec": percentile(e2e, 0.95),
        "e2e_p99_sec": percentile(e2e, 0.99),
        "mean_itl_sec": (
            statistics.mean(itl)
            if itl
            else None
        ),
    }

    summary_path = Path(
        str(out) + ".summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ) + "\n"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--out", required=True)

    p.add_argument(
        "--requests",
        type=int,
        required=True,
    )

    p.add_argument(
        "--input-tokens",
        required=True,
        help="single value or comma separated pattern",
    )

    p.add_argument(
        "--output-tokens",
        type=int,
        required=True,
    )

    p.add_argument(
        "--request-rate",
        default="inf",
        help="'inf' or requests/sec",
    )

    p.add_argument(
        "--max-client-concurrency",
        type=int,
        default=0,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=12345,
    )

    args = p.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
