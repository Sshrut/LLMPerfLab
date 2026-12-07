#!/usr/bin/env python3

import csv
import subprocess
import sys
import time

import psutil

out = sys.argv[1]

psutil.cpu_percent(interval=None)

with open(out, "w", newline="") as f:
    w = csv.writer(f)

    w.writerow([
        "epoch",
        "gpu",
        "gpu_util_pct",
        "gpu_mem_util_pct",
        "vram_used_mib",
        "vram_total_mib",
        "power_w",
        "cpu_pct",
        "ram_used_gib",
        "ram_pct",
    ])

    while True:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ]

        rows = subprocess.check_output(
            cmd,
            text=True,
        ).strip().splitlines()

        cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()

        for row in rows:
            gpu, util, memutil, used, total, power = [
                x.strip() for x in row.split(",")
            ]

            w.writerow([
                time.time(),
                gpu,
                util,
                memutil,
                used,
                total,
                power,
                cpu,
                vm.used / 1024**3,
                vm.percent,
            ])

        f.flush()
        time.sleep(0.5)
