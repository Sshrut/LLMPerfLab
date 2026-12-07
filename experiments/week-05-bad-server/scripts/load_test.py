import argparse
import asyncio
import json
import statistics
import time

import httpx


parser = argparse.ArgumentParser()

parser.add_argument("--endpoint", required=True)
parser.add_argument("--concurrency", type=int, required=True)
parser.add_argument("--requests", type=int, required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--output-tokens", type=int, default=64)

args = parser.parse_args()


URL = "http://127.0.0.1:8000" + args.endpoint

PROMPT = (
    "Explain why KV cache improves autoregressive "
    "large language model inference performance."
)


def percentile(values, p):
    if not values:
        return None

    values = sorted(values)

    index = int(
        round(
            (len(values) - 1)
            * p
        )
    )

    return values[index]


semaphore = asyncio.Semaphore(
    args.concurrency
)


async def one_request(client, request_id):

    async with semaphore:

        start_epoch = time.time()
        start = time.perf_counter()

        try:
            response = await client.post(
                URL,
                json={
                    "request_id": request_id,
                    "prompt": PROMPT,
                    "max_new_tokens": args.output_tokens,
                },
                timeout=600,
            )

            end = time.perf_counter()
            end_epoch = time.time()

            data = {}

            try:
                data = response.json()
            except Exception:
                pass

            return {
                "request_id": request_id,
                "status_code": response.status_code,
                "client_start_epoch": start_epoch,
                "client_end_epoch": end_epoch,
                "client_latency_sec": end - start,
                "server_generate_sec":
                    data.get("generate_elapsed_sec"),
                "server_thread_id":
                    data.get("thread_id"),
                "generated_tokens":
                    data.get("generated_tokens"),
                "error": None,
            }

        except Exception as e:

            end = time.perf_counter()
            end_epoch = time.time()

            return {
                "request_id": request_id,
                "status_code": None,
                "client_start_epoch": start_epoch,
                "client_end_epoch": end_epoch,
                "client_latency_sec": end - start,
                "server_generate_sec": None,
                "server_thread_id": None,
                "generated_tokens": None,
                "error": str(e),
            }


async def main():

    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )

    async with httpx.AsyncClient(
        limits=limits,
    ) as client:

        experiment_start = time.perf_counter()

        tasks = [
            one_request(client, i)
            for i in range(args.requests)
        ]

        results = await asyncio.gather(
            *tasks
        )

        wall_sec = (
            time.perf_counter()
            - experiment_start
        )


    successes = [
        row
        for row in results
        if row["status_code"] == 200
    ]

    latencies = [
        row["client_latency_sec"]
        for row in successes
    ]


    summary = {
        "endpoint": args.endpoint,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "output_tokens_per_request":
            args.output_tokens,
        "successful": len(successes),
        "failed":
            args.requests - len(successes),
        "wall_sec": wall_sec,
        "requests_per_sec":
            len(successes) / wall_sec
            if wall_sec else None,
        "output_tokens_per_sec":
            (
                len(successes)
                * args.output_tokens
                / wall_sec
            )
            if wall_sec else None,
        "mean_latency_sec":
            statistics.mean(latencies)
            if latencies else None,
        "median_latency_sec":
            statistics.median(latencies)
            if latencies else None,
        "p95_latency_sec":
            percentile(latencies, 0.95),
        "p99_latency_sec":
            percentile(latencies, 0.99),
        "max_latency_sec":
            max(latencies)
            if latencies else None,
    }


    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


    with open(
        args.output,
        "w",
    ) as f:
        for row in results:
            f.write(
                json.dumps(row)
                + "\n"
            )


    with open(
        args.output + ".summary.json",
        "w",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )


asyncio.run(main())
