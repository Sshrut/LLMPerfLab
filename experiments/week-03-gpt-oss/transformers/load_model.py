import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"


print("=" * 70)
print("SYSTEM")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))

print(
            "VRAM before load:",
                round(torch.cuda.memory_allocated() / 1024**3, 3),
                    "GB"
                    )


print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH
            )


print("Loading model...")

start = time.perf_counter()


model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
                torch_dtype="auto",
                    device_map="auto",
                    )


load_time = time.perf_counter() - start


print("\n")
print("=" * 70)
print("MODEL LOADED")
print("=" * 70)

print(
            "Load time:",
                round(load_time, 2),
                    "seconds"
                    )

print(
            "Allocated VRAM:",
                round(torch.cuda.memory_allocated() / 1024**3, 3),
                    "GB"
                    )

print(
            "Reserved VRAM:",
                round(torch.cuda.memory_reserved() / 1024**3, 3),
                    "GB"
                    )


input(
            "\nModel is loaded. Press ENTER when you are done checking nvidia-smi..."
            )
