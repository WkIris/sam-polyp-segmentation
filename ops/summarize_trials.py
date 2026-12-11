"""Choose E3 experiment candidates using the frozen validation protocol."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ARM_CATEGORY = {
    "color_exchange": "color",
    "hard_background": "loss",
    "uncertain_points": "loss",
    "neck_norm": "architecture",
    "hq_fusion": "architecture",
    "cosine": "schedule",
}
SEEDS = (42, 2026, 3407)
METRICS = ("dice", "iou", "boundary_iou")
COORDINATES = ("x0", "y0", "x1", "y1")
MIN_CHANGE_PP = {
    "rough_dice": 0.50,
    "exact_dice": -0.50,
    "rough_boundary_iou": -0.50,
    "low_fill_rough_dice": -1.00,
}
BOOTSTRAP_REPLICATES = 10_000
COMBO_MIN_CHANGE_PP = 0.20
EPS = 1e-12


@dataclass(frozen=True)
class Protocol:
    keys: list
    exact: np.ndarray
    rough: np.ndarray
    low_fill: np.ndarray
    groups: np.ndarray


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def row_key(row):
    return row["image_id"], row.get("instance_id", ""), row["condition"], *(float(row[key]) for key in COORDINATES)


def read_protocol(val_prompts, split_manifest):
    keys = [row_key(row) for row in read_csv(val_prompts)]
    exact = np.array([i for i, key in enumerate(keys) if key[2] == "exact"], dtype=int)
    rough = np.array([i for i, key in enumerate(keys) if key[2] == "jitter"], dtype=int)
    exact_keys = {(keys[i][0], keys[i][1]): keys[i] for i in exact}
    rough_keys = {(keys[i][0], keys[i][1]) for i in rough}
    val_rows = [row for row in read_csv(split_manifest) if row["split"] == "val"]
    by_id = {row["image_id"]: row for row in val_rows}
    if (len(keys) != 300 or len(exact) != 150 or len(rough) != 150 or len(exact_keys) != 150
            or exact_keys.keys() != rough_keys or len(val_rows) != len(by_id)
            or by_id.keys() != {key[0] for key in exact_keys}):
        raise ValueError("Expected 150 validation images, each with one exact and one jitter prompt.")

    low_fill, group_names = [], []
    for index in rough:
        image_id, instance_id, *_ = keys[index]
        row = by_id[image_id]
        width, height = int(row["width"]), int(row["height"])
        area = round(float(row["foreground_fraction"]) * width * height)
        _, _, _, x0, y0, x1, y1 = exact_keys[(image_id, instance_id)]
        box_area = (x1 - x0 + 1) * (y1 - y0 + 1)
        if not row["group_id"] or not (0 <= x0 <= x1 < width and 0 <= y0 <= y1 < height and 0 < area <= box_area):
            raise ValueError(f"Invalid mask geometry or group for validation image {image_id}.")
        if area / box_area < 0.60:
            low_fill.append(index)
        group_names.append(row["group_id"])
    if not low_fill:
        raise ValueError("The validation manifest has no low-fill images.")
    _, groups = np.unique(group_names, return_inverse=True)
    return Protocol(keys, exact, rough, np.asarray(low_fill), groups)


def read_scores(path, protocol):
    rows = read_csv(path)
    if [row_key(row) for row in rows] != protocol.keys:
        raise ValueError(f"Score rows do not match the frozen prompt order and coordinates: {path}")
    scores = {metric: np.asarray([float(row[metric]) for row in rows]) for metric in METRICS}
    if any(not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)) for values in scores.values()):
        raise ValueError(f"Invalid scores in {path}")
    return scores


def absolute_scores(scores, protocol):
    return {
        "exact": {metric: float(scores[metric][protocol.exact].mean()) for metric in METRICS},
        "jitter": {metric: float(scores[metric][protocol.rough].mean()) for metric in METRICS},
        "low_fill_jitter_dice": float(scores["dice"][protocol.low_fill].mean()),
    }


def compare(scores, baseline, protocol):
    dice = scores["dice"] - baseline["dice"]
    boundary = scores["boundary_iou"] - baseline["boundary_iou"]
    return {
        "rough_dice": float(100 * dice[protocol.rough].mean()),
        "exact_dice": float(100 * dice[protocol.exact].mean()),
        "rough_boundary_iou": float(100 * boundary[protocol.rough].mean()),
        "low_fill_rough_dice": float(100 * dice[protocol.low_fill].mean()),
    }


def meets_guardrails(changes):
    return all(changes[metric] + EPS >= minimum for metric, minimum in MIN_CHANGE_PP.items())


def bootstrap_interval(image_deltas, groups):
    # Sample groups as units, retaining the equal-per-image mean inside each draw.
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=image_deltas)
    draws = np.random.default_rng(42).integers(len(counts), size=(BOOTSTRAP_REPLICATES, len(counts)))
    changes_pp = 100 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(changes_pp, [0.025, 0.975]).tolist()


def confirm(arm, get_scores, protocol):
    paired, failed = [], []
    for seed in SEEDS:
        scores, control = get_scores(arm, seed), get_scores("baseline", seed)
        if scores is None or control is None:
            failed.append(seed)
        else:
            paired.append((scores, control))
    if failed:
        return {"status": "incomplete", "failed_pair_seeds": failed}

    changes = [compare(scores, control, protocol) for scores, control in paired]
    averages = {key: float(np.mean([row[key] for row in changes])) for key in MIN_CHANGE_PP}
    gains = [row["rough_dice"] for row in changes]
    average_per_image = np.mean([scores["dice"][protocol.rough] - control["dice"][protocol.rough]
                                 for scores, control in paired], axis=0)
    interval = bootstrap_interval(average_per_image, protocol.groups)
    checks = {
        "mean_guardrails": meets_guardrails(averages),
        "at_least_two_improved_seeds": sum(gain > 0 for gain in gains) >= 2,
        "worst_seed_at_least_minus_0_50_pp": min(gains) + EPS >= -0.50,
        "paired_interval_excludes_zero": interval[0] > 0,
    }
    return {
        "status": "confirmed" if all(checks.values()) else "below_gate",
        "seed_changes_pp": dict(zip(map(str, SEEDS), changes)),
        "seed_scores": {str(seed): absolute_scores(scores, protocol) for seed, (scores, _) in zip(SEEDS, paired)},
        "mean_changes_pp": averages,
        "rough_dice_bootstrap_95ci_pp": interval,
        "checks": checks,
    }


def summarize_trials(run_root, val_prompts, split_manifest, *, phase="screen", failed_runs=()):
    if phase not in {"screen", "confirm", "combo"}:
        raise ValueError(f"Unknown selection phase: {phase}")
    failed = set(failed_runs)
    if any(arm not in {"baseline", *ARM_CATEGORY, "combo"} or seed not in SEEDS for arm, seed in failed):
        raise ValueError("A failed run must name a known arm and seed.")
    protocol = read_protocol(val_prompts, split_manifest)
    loaded = {}

    def get_scores(arm, seed):
        key = arm, seed
        if key in failed:
            return None
        if key not in loaded:
            path = run_root / "scores" / arm / str(seed) / "metrics.csv"
            if not path.is_file():
                raise ValueError(f"Missing score for {arm}:{seed}: {path}")
            loaded[key] = read_scores(path, protocol)
        return loaded[key]

    baseline = get_scores("baseline", SEEDS[0])
    if baseline is None:
        raise ValueError("The baseline seed 42 score is required for screening.")
    screened = {}
    for arm in ARM_CATEGORY:
        scores = get_scores(arm, SEEDS[0])
        if scores is None:
            screened[arm] = {"status": "failed"}
            continue
        delta = compare(scores, baseline, protocol)
        screened[arm] = {
            "status": "passes" if meets_guardrails(delta) else "below_gate",
            "changes_pp": delta,
            "scores": absolute_scores(scores, protocol),
        }
    shortlist = [arm for arm in ARM_CATEGORY if screened[arm]["status"] == "passes"]
    shortlist.sort(key=lambda arm: -screened[arm]["changes_pp"]["rough_dice"])
    shortlist = shortlist[:2]
    result = {
        "phase": phase,
        "seeds": SEEDS,
        "validation": {
            "images": len(protocol.rough), "groups": int(len(np.unique(protocol.groups))),
            "low_fill_images": len(protocol.low_fill),
            "prompts_sha256": sha256(val_prompts.read_bytes()).hexdigest(),
            "split_manifest_sha256": sha256(split_manifest.read_bytes()).hexdigest(),
        },
        "arm_order": list(ARM_CATEGORY),
        "minimum_changes_pp": MIN_CHANGE_PP,
        "group_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "failed_runs": [f"{arm}:{seed}" for arm, seed in sorted(failed)],
        "baseline_seed42": absolute_scores(baseline, protocol),
        "screening": screened,
        "shortlist": shortlist,
        "confirmation": {},
        "confirmed": [],
        "combo_components": [],
        "best_single": "baseline",
        "winner": "baseline",
    }
    if phase == "screen":
        return result

    confirmation = {arm: confirm(arm, get_scores, protocol) for arm in shortlist}
    confirmed = [arm for arm in ARM_CATEGORY if confirmation.get(arm, {}).get("status") == "confirmed"]
    confirmed.sort(key=lambda arm: -confirmation[arm]["mean_changes_pp"]["rough_dice"])
    best_single = confirmed[0] if confirmed else "baseline"
    combo_components = confirmed if len({ARM_CATEGORY[arm] for arm in confirmed}) == 2 else []
    result.update(confirmation=confirmation, confirmed=confirmed, combo_components=combo_components,
                  best_single=best_single, winner=best_single)
    if phase == "confirm":
        return result

    if not combo_components:
        raise ValueError("A combo requires two confirmed arms from distinct categories.")
    combo = confirm("combo", get_scores, protocol)
    if combo["status"] != "incomplete":
        gains = [compare(get_scores("combo", seed), get_scores(best_single, seed), protocol)["rough_dice"]
                 for seed in SEEDS]
        average = float(np.mean(gains))
        combo["against_best_single"] = {
            "arm": best_single,
            "rough_dice_seed_changes_pp": dict(zip(map(str, SEEDS), gains)),
            "rough_dice_mean_change_pp": average,
            "rough_dice_minimum_change_pp": COMBO_MIN_CHANGE_PP,
        }
        if combo["status"] == "confirmed" and average + EPS >= COMBO_MIN_CHANGE_PP and sum(x > 0 for x in gains) >= 2:
            result["winner"] = "combo"
        else:
            combo["status"] = "below_gate"
    result["combo"] = combo
    return result


def failed_run(value):
    arm, sep, seed = value.partition(":")
    if not sep or not seed.isdecimal():
        raise argparse.ArgumentTypeError("Use ARM:SEED to record a known failed run.")
    return arm, int(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--val-prompts", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("screen", "confirm", "combo"))
    parser.add_argument("--failed-run", action="append", default=[], type=failed_run)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = summarize_trials(args.run_root, args.val_prompts, args.split_manifest,
                                  phase=args.phase, failed_runs=args.failed_run)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Selection failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
