"""Collect completed trial receipts and checkpoints on the training host."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def collect(run_root, historical, output):
    for required in ("screen.json", "confirm.json", "input_hashes.json", "environment.txt"):
        if not (run_root / required).is_file():
            raise FileNotFoundError(run_root / required)

    temporary = output.with_suffix(".part")
    with tarfile.open(temporary, "w:gz", compresslevel=3) as archive:
        for before in sorted(run_root.iterdir()):
            if before.suffix in {".csv", ".json", ".log", ".txt"} and before.is_file():
                archive.add(before, arcname=before.name, recursive=False)
        for tree in ("scores", "stress_scores", "training", "smoke"):
            for source in sorted((run_root / tree).rglob("*")):
                if not source.is_file() or source.suffix == ".tmp" or source.name == "last.pt":
                    continue
                if tree == "smoke" and source.suffix == ".pt":
                    continue
                archive.add(source, arcname=source.relative_to(run_root).as_posix(), recursive=False)
        archive.add(historical, arcname="reference_E3_best.pt", recursive=False)
    temporary.replace(output)
    with output.open("rb") as stream:
        receipt = {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "bytes": output.stat().st_size}
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.run_root, args.historical, args.output)


if __name__ == "__main__":
    main()
