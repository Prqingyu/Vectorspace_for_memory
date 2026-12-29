"""Local BGE encoder. Model directory is the first CLI argument."""

import hashlib
import os
import sys

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

base = Path(sys.argv[1])
for name, h in [
    ("model.onnx", "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"),
    (
        "tokenizer.json",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
]:
    if hashlib.sha256((base / name).read_bytes()).hexdigest() != h:
        raise ValueError(f"Unexpected SHA256 for {name}")
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
tok.enable_padding()
opt = ort.SessionOptions()
opt.intra_op_num_threads = 4
model = ort.InferenceSession(
    str(base / "model.onnx"), opt, providers=["CPUExecutionProvider"]
)


def encode(strings):
    blocks = []
    for i in range(0, len(strings), 64):
        batch = tok.encode_batch(strings[i : i + 64])
        feed = {
            k: np.array([getattr(x, a) for x in batch], np.int64)
            for k, a in zip(
                ["input_ids", "attention_mask", "token_type_ids"],
                ["ids", "attention_mask", "type_ids"],
            )
        }
        blocks.append(model.run(None, feed)[0][:, 0].copy())
    X = np.vstack(blocks)
    return X / np.linalg.norm(X, axis=1, keepdims=True)
