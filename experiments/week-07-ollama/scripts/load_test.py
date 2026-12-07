import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx


BASE_URL = "http://127.0.0.1:11434/api/generate"


def percentile(values, p):
    if not values:
        return None

    values = sorted(values)

    index = round(
        (len(values) - 1)
        * p
    )

    return values[index]


def ns_to_sec(value):
    if value is None:
        return None

    return value / 1_000_000_000


def make_prompt(request_id):

    marker = (
        f"workload-{request_id:03d}-"
        "gpu-scheduling-"
    )

    unit = (
        f"{marker} "
        "Explain how an LLM inference server "
        "handles requests, KV cache, GPU compute, "
        "queueing, batching, and scheduling. "
    )

    # Reasonably sized but deterministic prompt.
    return (
        unit * 40
        + "\nGive a concise technical answer."
    )


async def one_request(
    client,
    semaphore,
    request_id,
    args,
):

    async with semaphore:

        payload = {
            "model": args.model,
            "prompt": make_prompt(
                request_id
            ),
            "stream": True,
            "keep_alive": -1,
            "options": {
                "num_ctx":
                    args.num_ctx,

                "num_predict":
                    args.num_predict,

                "temperature":
                    0,
            },
        }


        start_epoch = time.time()
        start_perf = time.perf_counter()

        first_token_perf = None

        final = {}

        status = None
        error = None
        error_body = None


        try:

            async with client.stream(
                "POST",
                BASE_URL,
                json=payload,
            ) as response:

                status = (
                    response.status_code
                )


                if status != 200:

                    body = (
                        await response.aread()
                    )

                    error_body = (
                        body.decode(
                            errors="replace"
                        )
                    )

                else:

                    async for line in (
                        response.aiter_lines()
                    ):

                        if not line:
                            continue

                        try:
                            event = json.loads(
                                line
                            )

                        except Exception:
                            continue


                        # gpt-oss may stream thinking
                        # before normal response text.
                        generated_piece = (
                            event.get(
                                "thinking"
                            )
                            or
                            event.get(
                                "response"
                            )
                        )


                        if (
                            first_token_perf
                            is None
                            and
                            generated_piece
                        ):

                            first_token_perf = (
                                time.perf_counter()
                            )


                        if event.get("done"):

                            final = event


        except Exception as exc:

            error = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )


        end_perf = time.perf_counter()
        end_epoch = time.time()


        client_latency = (
            end_perf
            - start_perf
        )


        ttft = None

        if first_token_perf is not None:

            ttft = (
                first_token_perf
                - start_perf
            )


        eval_count = final.get(
            "eval_count"
        )

        eval_duration_ns = final.get(
            "eval_duration"
        )


        ollama_decode_tps = None

        if (
            eval_count
            and
            eval_duration_ns
            and
            eval_duration_ns > 0
        ):

            ollama_decode_tps = (
                eval_count
                /
                (
                    eval_duration_ns
                    / 1_000_000_000
                )
            )


        return {
            "request_id":
                request_id,

            "test_name":
                args.name,

            "parallel":
                args.parallel,

            "max_queue":
                args.max_queue,

            "num_ctx":
                args.num_ctx,

            "concurrency":
                args.concurrency,

            "request_start_epoch":
                start_epoch,

            "request_end_epoch":
                end_epoch,

            "http_status":
                status,

            "error":
                error,

            "error_body":
                error_body,

            "client_latency_sec":
                client_latency,

            "ttft_sec":
                ttft,

            "done_reason":
                final.get(
                    "done_reason"
                ),

            "prompt_eval_count":
                final.get(
                    "prompt_eval_count"
                ),

            "eval_count":
                eval_count,

            "ollama_total_sec":
                ns_to_sec(
                    final.get(
                        "total_duration"
                    )
                ),

            "ollama_load_sec":
                ns_to_sec(
                    final.get(
                        "load_duration"
                    )
                ),

            "ollama_prompt_eval_sec":
                ns_to_sec(
                    final.get(
                        "prompt_eval_duration"
                    )
                ),

            "ollama_eval_sec":
                ns_to_sec(
                    eval_duration_ns
                ),

            "ollama_decode_tps":
                ollama_decode_tps,
        }


async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--model",
        default="gpt-oss:20b",
    )

    parser.add_argument(
        "--parallel",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--max-queue",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--num-ctx",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--requests",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--num-predict",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()


    semaphore = asyncio.Semaphore(
        args.concurrency
    )


    timeout = httpx.Timeout(
        args.timeout,
        connect=30,
    )


    async with httpx.AsyncClient(
        timeout=timeout
    ) as client:

        tasks = [
            one_request(
                client,
                semaphore,
                i,
                args,
            )
            for i in range(
                args.requests
            )
        ]


        wall_start = (
            time.perf_counter()
        )


        results = await asyncio.gather(
            *tasks
        )


        wall_sec = (
            time.perf_counter()
            - wall_start
        )


    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for row in results:

            f.write(
                json.dumps(row)
                + "\n"
            )


    successful = [
        r
        for r in results
        if (
            r["http_status"] == 200
            and
            r["error"] is None
        )
    ]


    failed = [
        r
        for r in results
        if r not in successful
    ]


    latencies = [
        r["client_latency_sec"]
        for r in successful
    ]


    ttfts = [
        r["ttft_sec"]
        for r in successful
        if r["ttft_sec"] is not None
    ]


    eval_tokens = sum(
        r["eval_count"] or 0
        for r in successful
    )


    prompt_counts = [
        r["prompt_eval_count"]
        for r in successful
        if r["prompt_eval_count"]
        is not None
    ]


    server_decode_tps = [
        r["ollama_decode_tps"]
        for r in successful
        if r["ollama_decode_tps"]
        is not None
    ]


    status_counts = Counter(
        str(r["http_status"])
        for r in results
    )


    errors = Counter()

    for r in failed:

        key = (
            r["error"]
            or
            r["error_body"]
            or
            f"HTTP {r['http_status']}"
        )

        errors[key] += 1


    summary = {
        "name":
            args.name,

        "model":
            args.model,

        "parallel":
            args.parallel,

        "max_queue":
            args.max_queue,

        "num_ctx":
            args.num_ctx,

        "concurrency":
            args.concurrency,

        "requests":
            args.requests,

        "num_predict":
            args.num_predict,

        "successful":
            len(successful),

        "failed":
            len(failed),

        "status_counts":
            dict(status_counts),

        "error_counts":
            dict(errors),

        "wall_sec":
            wall_sec,

        "requests_per_sec":
            (
                len(successful)
                / wall_sec
                if wall_sec > 0
                else None
            ),

        "total_eval_tokens":
            eval_tokens,

        "aggregate_output_tps":
            (
                eval_tokens
                / wall_sec
                if wall_sec > 0
                else None
            ),

        "mean_client_latency_sec":
            (
                statistics.mean(
                    latencies
                )
                if latencies
                else None
            ),

        "median_client_latency_sec":
            (
                statistics.median(
                    latencies
                )
                if latencies
                else None
            ),

        "p95_client_latency_sec":
            percentile(
                latencies,
                0.95,
            ),

        "p99_client_latency_sec":
            percentile(
                latencies,
                0.99,
            ),

        "max_client_latency_sec":
            (
                max(latencies)
                if latencies
                else None
            ),

        "mean_ttft_sec":
            (
                statistics.mean(
                    ttfts
                )
                if ttfts
                else None
            ),

        "p95_ttft_sec":
            percentile(
                ttfts,
                0.95,
            ),

        "mean_prompt_eval_count":
            (
                statistics.mean(
                    prompt_counts
                )
                if prompt_counts
                else None
            ),

        "mean_ollama_decode_tps":
            (
                statistics.mean(
                    server_decode_tps
                )
                if server_decode_tps
                else None
            ),
    }


    summary_path = Path(
        str(output_path)
        + ".summary.json"
    )


    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )


    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
