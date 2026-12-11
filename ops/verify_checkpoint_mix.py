"""Recompute the checkpoint-mix pilot from stored original-sized validation masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ops.summarize_trials import SEEDS, bootstrap_interval, read_csv, read_protocol, row_key
from ops.verify_trials import load_mask
from sam_polyp.data import dice_iou
from sam_polyp.evaluate import boundary_iou, file_hash


CONDITIONS = ("exact", "jitter", "loose15", "loose30")


def verified_rows(directory, prompts, truths):
    all_rows = read_csv(directory / "metrics.csv")
    if len(all_rows) != len(prompts) or {row_key(row) for row in all_rows} != {row_key(row) for row in prompts}:
        raise ValueError(f"Score geometry disagrees with the fixed prompt lists: {directory}")
    by_key = {}
    for index, row in enumerate(all_rows):
        truth = truths[row["image_id"]]
        filename = f"masks/mask_{index:04d}.png"
        if row["mask_path"] != filename:
            raise ValueError(f"Unexpected mask path at {directory}/{index}")
        prediction = load_mask(directory / filename, prediction=True)
        if prediction.shape != truth.shape or hashlib.sha256(prediction.tobytes()).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"Invalid mask size or digest at {directory}/{filename}")
        dice, iou = dice_iou(prediction, truth)
        measurements = {"dice": dice, "iou": iou, "fp_pixels": np.count_nonzero(prediction & ~truth),
                        "fn_pixels": np.count_nonzero(truth & ~prediction)}
        if index % 17 == 0 or index == len(all_rows) - 1:
            measurements["boundary_iou"] = boundary_iou(prediction, truth)
        if any(abs(float(row[metric]) - value) > 1e-12 for metric, value in measurements.items()):
            raise ValueError(f"Mask metrics differ at {directory}/{filename}")
        by_key[row_key(row)] = row
    return by_key


def run(source, staged, dataset):
    protocol = read_protocol(source / "val_prompts.csv", source / "val_groups.csv")
    standard, stress = [read_csv(source / name) for name in ("val_prompts.csv", "stress_prompts.csv")]
    ordered_ids = [protocol.keys[index][:2] for index in protocol.rough]
    truths = {row["image_id"]: load_mask(dataset / row["mask_path"], prediction=False)
              for row in standard if row["condition"] == "exact"}
    prompts = {row_key(row)[:3]: row_key(row) for row in (*standard, *stress)}
    low = {protocol.keys[index][0] for index in protocol.low_fill}
    subsets = {"jitter": np.asarray([sample[0] in low for sample in ordered_ids])}
    by_kind, total = {kind: {} for kind in ("merge", "mirror", "continued", "loose", "e3")}, 0
    for seed in SEEDS:
        for kind, sets in (("continued", ("scores", "stress_scores")), ("loose", ("scores", "stress_scores")),
                           ("e3", ("scores",))):
            by_kind[kind][seed] = {row_key(row): row for directory in sets
                                   for row in read_csv(source / directory / kind / str(seed) / "metrics.csv")}
        for kind in ("merge", "mirror"):
            directory = staged / str(seed) / kind
            if directory.is_dir():
                proof = json.loads((directory / "score_verified.json").read_text())
                weight = (staged / str(seed) / "merged.pt" if kind == "merge" else
                          source / "training/continued" / str(seed) / "best.pt")
                if proof["weights_sha256"] != file_hash(weight) or proof["rows"] != 600 or proof["seed"] != seed:
                    raise ValueError(f"Prediction provenance did not match the checkpoint: {kind}/{seed}")
                by_kind[kind][seed] = verified_rows(directory, (*standard, *stress), truths)
                total += len(by_kind[kind][seed])
    conditions = {"exact": ("exact", "dice"), "jitter": ("jitter", "dice"),
                  "boundary": ("jitter", "boundary_iou"), "low_fill": ("jitter", "dice"),
                  "loose15": ("loose15", "dice"), "loose30": ("loose30", "dice")}
    aligned = {kind: {} for kind in by_kind}
    for kind, runs in by_kind.items():
        for seed, rows in runs.items():
            columns = {}
            for name, (condition, field) in conditions.items():
                keys = [prompts[(*sample, condition)] for sample in ordered_ids]
                if not all(key in rows for key in keys):
                    continue
                values = np.asarray([float(rows[key][field]) for key in keys])
                columns[name] = values[subsets[condition]] if name == "low_fill" else values
            if "loose30" in columns:
                columns["pressure"] = (columns["loose15"] + columns["loose30"]) / 2
            aligned[kind][seed] = columns
    absolute = {kind: {str(seed): {key: float(values.mean() * 100) for key, values in columns.items()}
                       for seed, columns in runs.items()} for kind, runs in aligned.items()}
    comparisons = {}
    for candidate in ("merge", "mirror"):
        comparisons[candidate] = {}
        candidate_seeds = sorted(aligned[candidate])
        for control in ("e3", "continued", "loose"):
            deltas = {}
            for key in (*conditions, "pressure"):
                differences = [aligned[candidate][seed][key] - aligned[control][seed][key]
                               for seed in candidate_seeds if key in aligned[control][seed]]
                if not differences:
                    continue
                pooled = np.mean(differences, axis=0)
                deltas[key] = {"mean_pp": float(pooled.mean() * 100),
                               "seeds_pp": [float(row.mean() * 100) for row in differences]}
                if key in ("jitter", "pressure"):
                    deltas[key]["group_bootstrap_interval_pp"] = bootstrap_interval(pooled, protocol.groups)
            comparisons[candidate][control] = deltas
    return {"new_masks_verified": total, "scores_percent": absolute, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "staged", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.archive, args.staged, args.dataset)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {result['new_masks_verified']} new masks and wrote {args.output}.")


if __name__ == "__main__":
    main()
