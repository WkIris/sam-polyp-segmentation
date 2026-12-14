"""Verify the course bundle, and optionally compare recomputed archival results."""
import argparse
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "exports/课程最终版/复现材料"
NAMES = ("audit.json", "clicks.csv", "contrasts.csv", "epochs.csv", "mean_sd.csv",
         "reloads.csv", "seeds.csv", "tables.json", "validation.csv")


def verify():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Compare the nine original outputs in a new folder")
    args = parser.parse_args()
    lines = (BUNDLE/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        with (BUNDLE/name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed course file: {name}")
    print(f"Verified {len(lines)} course files.")
    if args.results is not None:
        ref = BUNDLE/"末轮复验"
        if args.results.resolve() == ref.resolve():
            raise ValueError("Point --results to the independent summary folder")
        for name in NAMES:
            data = (args.results/name).read_bytes().replace(b"\r\n", b"\n")
            if data != (ref/name).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"Recomputed file differs: {name}")
        print(f"All {len(NAMES)} archived results match (line endings normalized).")


if __name__ == "__main__":
    verify()
