from huggingface_hub import snapshot_download


repo = "openai/gpt-oss-20b"

dest = (
    "/workspace/week6-batching/"
    "models/gpt-oss-20b"
)


print("Downloading:", repo)
print("Destination:", dest)


snapshot_download(
    repo_id=repo,
    local_dir=dest,
    ignore_patterns=[
        "original/*",
        "metal/*",
    ],
)


print("DOWNLOAD COMPLETE")
