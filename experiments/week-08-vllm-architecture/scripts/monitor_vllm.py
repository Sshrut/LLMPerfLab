#!/usr/bin/env python3

import argparse
import csv
import re
import time
from datetime import datetime, timezone

import httpx


WANTED = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions",
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:prompt_tokens_cached",
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens",
    "vllm:generation_tokens_total",
    "vllm:generation_tokens",
    "vllm:request_queue_time_seconds",
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
)

METRIC_RE = re.compile(
    r'^([^\s{]+)(\{[^}]*\})?\s+([-+0-9.eE]+)$'
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument(
        "--url",
        default="http://127.0.0.1:8000/metrics",
    )
    args = p.parse_args()

    with open(args.out, "w", newline="") as f, \
            httpx.Client(timeout=10.0) as client:

        w = csv.writer(f)

        w.writerow([
            "timestamp_iso",
            "epoch",
            "metric",
            "labels",
            "value",
        ])

        while True:
            ts_iso = datetime.now(timezone.utc).isoformat()
            epoch = time.time()

            try:
                text = client.get(args.url).text

                for line in text.splitlines():
                    if not line or line.startswith("#"):
                        continue

                    m = METRIC_RE.match(line)

                    if not m:
                        continue

                    metric, labels, value = m.groups()

                    if any(metric.startswith(x) for x in WANTED):
                        w.writerow([
                            ts_iso,
                            epoch,
                            metric,
                            labels or "",
                            value,
                        ])

                f.flush()

            except Exception as exc:
                w.writerow([
                    ts_iso,
                    epoch,
                    "ERROR",
                    "",
                    str(exc),
                ])

                f.flush()

            time.sleep(args.interval)


if __name__ == "__main__":
    main()
