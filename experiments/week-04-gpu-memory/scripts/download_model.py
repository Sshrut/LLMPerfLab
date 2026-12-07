import argparse
from huggingface_hub import snapshot_download


parser = argparse.ArgumentParser()

parser.add_argument("--repo", required=True)
parser.add_argument("--dest", required=True)

args = parser.parse_args()


print("Downloading:")
print(args.repo)

print("Destination:")
print(args.dest)


snapshot_download(
    repo_id=args.repo,
    local_dir=args.dest,

    # We only need Transformers-format files.
    ignore_patterns=[
        "original/*",
        "metal/*",
    ],
)


print("DOWNLOAD COMPLETE")
