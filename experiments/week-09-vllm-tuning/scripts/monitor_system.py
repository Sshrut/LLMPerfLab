#!/usr/bin/env python3

import argparse
import csv
import subprocess
import time
from datetime import datetime, timezone

import psutil


def gpu_row():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
    ]

    line = subprocess.check_output(
        cmd,
        text=True,
    ).strip().splitlines()[0]

    return [x.strip() for x in line.split(",")]


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=0.5)

    args = p.parse_args()

    psutil.cpu_percent(interval=None)

    with open(args.out, "w", newline="") as f:

        w = csv.writer(f)

        w.writerow([
            "timestamp_iso",
            "epoch",
            "gpu_index",
            "gpu_util_pct",
            "gpu_mem_util_pct",
            "gpu_mem_used_mib",
            "gpu_mem_total_mib",
            "power_w",
            "cpu_util_pct",
            "ram_used_mib",
            "ram_total_mib",
            "ram_util_pct",
        ])

        while True:

            try:

                g = gpu_row()
                vm = psutil.virtual_memory()

                w.writerow([
                    datetime.now(timezone.utc).isoformat(),
                    time.time(),
                    g[0],
                    g[1],
                    g[2],
                    g[3],
                    g[4],
                    g[5],
                    psutil.cpu_percent(interval=None),
                    vm.used / 1024**2,
                    vm.total / 1024**2,
                    vm.percent,
                ])

                f.flush()

            except Exception as exc:

                w.writerow([
                    datetime.now(timezone.utc).isoformat(),
                    time.time(),
                    "ERROR",
                    str(exc),
                ])

                f.flush()

            time.sleep(args.interval)


if __name__ == "__main__":
    main()
