"""Recompute trial overlap and error counts from the downloaded masks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ops.summarize_trials import ARM_CATEGORY, read_protocol, read_scores, row_key
from sam_polyp.data import dice_iou
from sam_polyp.evaluate import boundary_iou


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_mask(path, *, prediction):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    if prediction and not np.all((pixels == 0) | (pixels == 255)):
        raise ValueError(f"Non-binary prediction: {path}")
    return pixels >= 128


def verify(root, dataset, *, expected_arms=tuple(ARM_CATEGORY), baseline_arm="baseline", include_stress=False):
    prompts = read_csv(root / "val_prompts.csv")
    protocol = read_protocol(root / "val_prompts.csv", root / "val_groups.csv")
    truths = {row["image_id"]: load_mask(dataset / row["mask_path"], prediction=False)
              for row in prompts if row["condition"] == "exact"}
    folders = {}
    canonical = sorted((root / "scores").glob("*/*/metrics.csv"))
    stress = sorted((root / "stress_scores").glob("*/*/metrics.csv")) if include_stress else []
    if include_stress and not stress:
        raise ValueError("Stress verification requires scored predictions.")
    stress_keys = list(map(row_key, read_csv(root / "stress_prompts.csv"))) if include_stress else []
    for metrics in (*canonical, *stress):
        folder = metrics.parent
        rows = read_csv(metrics)
        if metrics in canonical:
            read_scores(metrics, protocol)
            conditions = ("exact", "jitter")
        else:
            if list(map(row_key, rows)) != stress_keys:
                raise ValueError(f"Score rows do not match the fixed stress prompts: {metrics}")
            conditions = ("loose15", "loose30")
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        checked_boundaries = 0
        for index, row in enumerate(rows):
            expected_path = f"masks/mask_{index:04d}.png"
            if row["mask_path"] != expected_path:
                raise ValueError(f"Unexpected mask path in {metrics}: {row['mask_path']}")
            truth = truths[row["image_id"]]
            pred = load_mask(folder / expected_path, prediction=True)
            if truth.shape != pred.shape:
                raise ValueError(f"Size mismatch for {folder / expected_path}")
            if hashlib.sha256(pred.tobytes()).hexdigest() != row["mask_sha256"]:
                raise ValueError(f"Mask hash disagreement for {folder / expected_path}")
            dice, iou = dice_iou(pred, truth)
            expected = {"dice": dice, "iou": iou, "fp_pixels": np.count_nonzero(pred & ~truth),
                        "fn_pixels": np.count_nonzero(~pred & truth)}
            if index % 17 == 0 or index == len(rows) - 1:
                expected["boundary_iou"] = boundary_iou(pred, truth)
                checked_boundaries += 1
            if any(abs(float(row[key]) - value) > 1e-12 for key, value in expected.items()):
                raise ValueError(f"Mask metric disagreement for {folder / expected_path}")
        for condition in conditions:
            selected = [row for row in rows if row["condition"] == condition]
            if len(selected) != 150 or summary[condition]["count"] != len(selected):
                raise ValueError(f"Unexpected prompt counts in {metrics}")
            for key in ("dice", "iou", "boundary_iou"):
                mean = sum(float(row[key]) for row in selected) / len(selected)
                if abs(mean - summary[condition][key]) > 1e-12:
                    raise ValueError(f"Summary disagreement for {folder}: {condition} {key}")
        folders[folder.relative_to(root).as_posix()] = {"masks": len(rows), "boundary_spot_checks": checked_boundaries}
    failures = json.loads((root / "failures.json").read_text(encoding="utf-8"))
    for arm in (baseline_arm, *expected_arms):
        if f"scores/{arm}/42" not in folders and not (arm != baseline_arm and f"{arm}:42" in failures):
            raise ValueError(f"Missing or unexplained first-pass result: {arm}:42")
    return folders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_root, args.dataset), indent=2))


if __name__ == "__main__":
    main()
