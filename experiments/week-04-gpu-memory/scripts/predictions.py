import csv


CONTEXTS = [
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
]

MODELS = {
    "gpt-oss-20b": {
        "checkpoint_gib": 12.8,
        "layers": 24,
        "kv_heads": 8,
        "head_dim": 64,
        "sliding_window": 128,
    },
    "gpt-oss-120b": {
        "checkpoint_gib": 60.8,
        "layers": 36,
        "kv_heads": 8,
        "head_dim": 64,
        "sliding_window": 128,
    },
}


def predicted_kv_gib(model, context, batch=1):
    layers = model["layers"]

    full_layers = layers // 2
    sliding_layers = layers - full_layers

    full_tokens = full_layers * context

    sliding_tokens = (
        sliding_layers
        * min(context, model["sliding_window"])
    )

    # K + V
    kv = 2

    # BF16/FP16 = 2 bytes
    bytes_per_value = 2

    total_bytes = (
        batch
        * (full_tokens + sliding_tokens)
        * model["kv_heads"]
        * model["head_dim"]
        * kv
        * bytes_per_value
    )

    return total_bytes / 1024**3


rows = []

for name, model in MODELS.items():
    for context in CONTEXTS:
        rows.append({
            "model": name,
            "checkpoint_gib": model["checkpoint_gib"],
            "context": context,
            "batch": 1,
            "predicted_kv_gib": predicted_kv_gib(
                model,
                context,
            ),
        })


with open(
    "/workspace/week4-gpu-memory/predictions.csv",
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


for r in rows:
    print(
        f"{r['model']:15} "
        f"context={r['context']:6} "
        f"predicted_KV={r['predicted_kv_gib']:.3f} GiB"
    )
