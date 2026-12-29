"""Run the synthetic studies without reading personal archives or writing over published results."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "model", type=Path, help="Directory containing model.onnx and tokenizer.json"
)
parser.add_argument(
    "--all", action="store_true", help="Also run maps and earlier exploratory studies"
)
parser.add_argument(
    "--check",
    action="store_true",
    help="Compare main outcomes to the published snapshot",
)
args = parser.parse_args()
model = args.model.resolve()
dest = ROOT / "replay"
dest.mkdir(exist_ok=True)
for name in ("model.onnx", "tokenizer.json"):
    if not (model / name).is_file():
        parser.error(f"Missing {model / name}")
env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
with tempfile.TemporaryDirectory() as temp:
    work = Path(temp)
    for source in (ROOT / "experiments").iterdir():
        if source.suffix in (".txt", ".html"):
            shutil.copyfile(source, work / source.name)

    def run(study, *flags):
        print(f"Running {study} {' '.join(flags)}", flush=True)
        return subprocess.check_output(
            [sys.executable, str(ROOT / "experiments" / study), str(model), *flags],
            cwd=work,
            env=env,
        )

    run("traits.py")
    run("blind.py")
    if args.all:
        for script in ("keys.py", "synthetic.py", "single-user.py", "latent-mini.py"):
            run(script)
        for filename, flags in [("bench.json", []), ("digits.json", ["--digits"])]:
            (work / filename).write_bytes(run("bench.py", *flags))
    for item in work.iterdir():
        if item.suffix in (".json", ".html") and not item.name.endswith(
            "-template.html"
        ):
            shutil.copyfile(item, dest / item.name)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


observed = read(dest / "luna-results.json")
print(
    "32 questions | first | any@3 | both@3 | any@6 | both@6 | exception or other first"
)
for label, counts in observed["summary"]["all"].items():
    print(label, *counts)
print(f"Output: {dest}")
if args.check:
    for file in ("traits-results.json", "luna-results.json", "luna-control.json"):
        if read(dest / file) != read(ROOT / "results" / file):
            raise SystemExit(
                f"Snapshot mismatch: {file}. Check model, dependencies and rankings."
            )
    print("All three blind-study snapshots match.")
