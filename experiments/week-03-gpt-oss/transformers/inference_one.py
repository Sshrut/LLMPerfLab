import time
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/workspace/week3-gpt-oss/models/gpt-oss-20b"


print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
)

model.eval()


messages = [
    {
        "role": "user",
        "content": "Explain KV cache in one short paragraph."
    }
]


inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)

inputs = {
    key: value.to(model.device)
    for key, value in inputs.items()
}


input_token_count = inputs["input_ids"].shape[-1]


print("\nInput tokens:")
print(input_token_count)


torch.cuda.reset_peak_memory_stats()

torch.cuda.synchronize()

start = time.perf_counter()


with torch.no_grad():

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
    )


torch.cuda.synchronize()

elapsed = time.perf_counter() - start


generated_ids = outputs[0][input_token_count:]

output_token_count = len(generated_ids)

generated_text = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)


allocated_gb = (
    torch.cuda.memory_allocated()
    / 1024**3
)

reserved_gb = (
    torch.cuda.memory_reserved()
    / 1024**3
)

peak_gb = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)


print("\n")
print("=" * 70)
print("RESULT")
print("=" * 70)


print("\nGenerated text:")
print(generated_text)

print("\nInput tokens:")
print(input_token_count)

print("\nOutput tokens:")
print(output_token_count)

print("\nElapsed:")
print(f"{elapsed:.3f} seconds")

if elapsed > 0:
    print("\nOutput tokens/sec:")
    print(f"{output_token_count / elapsed:.2f}")

print("\nAllocated VRAM:")
print(f"{allocated_gb:.2f} GB")

print("\nReserved VRAM:")
print(f"{reserved_gb:.2f} GB")

print("\nPeak allocated VRAM:")
print(f"{peak_gb:.2f} GB")
