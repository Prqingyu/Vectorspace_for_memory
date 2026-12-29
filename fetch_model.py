"""Fetch the two public BGE files once. Existing files are never overwritten."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
FILES = {
    "tokenizer.json": (
        "tokenizer.json",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
    "onnx/model_quantized.onnx": (
        "model.onnx",
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    ),
}

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("models"))
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for remote, (local, expected) in FILES.items():
        path = args.directory / local
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"{args.endpoint.rstrip('/')}/Xenova/bge-small-zh-v1.5/resolve/{args.revision}/{remote}"
            with urlopen(
                Request(url, headers={"User-Agent": "VectorspaceForMemory/1.0"}),
                timeout=90,
            ) as response:
                data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(
                f"Unexpected SHA256 for {path}. Check revision and existing files."
            )
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print("Verified", path)
