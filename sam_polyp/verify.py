"""Ensure evaluation can reproduce a reference sample in another process."""

import csv
import json
from pathlib import Path
import sys

import torch


def verify(folder: Path, experiment: str):
    with (folder / "validation" / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        reference = list(csv.DictReader(stream))
    with (folder / "reload_check" / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        repeated = list(csv.DictReader(stream))
    if len(reference) != 300 or len(repeated) != 2 or reference[:2] != repeated:
        raise ValueError("The fresh process did not reproduce the held-out validation sample.")

    record = {"validation_rows": len(reference), "matching_reload_rows": len(repeated)}
    if experiment != "E0":
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        history = last["history"]
        selected = max(history, key=lambda entry: entry["jitter_dice"])
        if best["epoch"] != selected["epoch"] or last["epoch"] != len(history) or len(history) < 5:
            raise ValueError("The checkpoint selection or resume history is inconsistent.")
        if history[0]["epoch"] != 1 or history[-1]["epoch"] != len(history):
            raise ValueError("Non-contiguous history.")
        summary = json.loads((folder / "validation" / "summary.json").read_text(encoding="utf-8"))
        difference = abs(summary["jitter"]["dice"] - selected["jitter_dice"])
        if difference > 0.00001:
            raise ValueError(f"Recomputed validation score differs by {difference}.")
        record.update(best_epoch=best["epoch"], last_epoch=last["epoch"])
    (folder / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
