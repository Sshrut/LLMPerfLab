#!/usr/bin/env bash
set -u

ROOT=/workspace/week8-vllm
OUT="$ROOT/environment"

mkdir -p "$OUT"

date -Is > "$OUT/date.txt"
uname -srmo > "$OUT/uname.txt"

nvidia-smi > "$OUT/nvidia-smi.txt"

python --version > "$OUT/python-version.txt" 2>&1
vllm --version > "$OUT/vllm-version.txt" 2>&1 || true
uv --version > "$OUT/uv-version.txt" 2>&1 || true

free -h > "$OUT/ram.txt"

python - <<'PY' > "$OUT/python-env.txt"
import sys
import torch
import vllm

print("python:", sys.version)
print("torch:", torch.__version__)
print("torch_cuda:", torch.version.cuda)
print("vllm:", vllm.__version__)
print("cuda_available:", torch.cuda.is_available())

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu:", torch.cuda.get_device_name(0))
    print("gpu_count:", torch.cuda.device_count())
    print("total_vram_gib:", p.total_memory / 1024**3)
PY

python - <<'PY' > "$OUT/model-info.json"
import json
from huggingface_hub import model_info
from transformers import AutoConfig

model = "openai/gpt-oss-20b"

info = model_info(model)
cfg = AutoConfig.from_pretrained(
    model,
    cache_dir="/workspace/hf_cache",
)

print(json.dumps({
    "model": model,
    "hf_revision_sha": info.sha,
    "config": cfg.to_dict(),
}, indent=2, default=str))
PY

echo "Environment captured in $OUT"
