"""Compare E3 follow-up recipes against E3 and their fixed seed-42 constituents."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ops.summarize_trials import (
    BOOTSTRAP_REPLICATES, COMBO_MIN_CHANGE_PP, EPS, MIN_CHANGE_PP, SEEDS,
    absolute_scores, compare, confirm, failed_run, meets_guardrails, read_csv,
    read_protocol, read_scores,
)


REFERENCE_ARMS = ("baseline", "cosine", "neck_norm")
ARM_ORDER = ("cosine_neck", "low_fill", "cosine_low_fill")
CONSTITUENTS = {
    "cosine_neck": ("cosine", "neck_norm"),
    "cosine_low_fill": ("cosine", "low_fill"),
}
ERROR_FIELDS = {"fp_over_gt": "fp_pixels", "fn_over_gt": "fn_pixels"}


def read_areas(split_manifest, protocol):
    areas = {}
    for row in read_csv(split_manifest):
        if row["split"] == "val":
            pixels = int(row["width"]) * int(row["height"])
            areas[row["image_id"]] = (round(float(row["foreground_fraction"]) * pixels), pixels)
    return np.asarray([areas[key[0]] for key in protocol.keys]).T


def score_with_errors(path, protocol, areas, pixels):
    scores = read_scores(path, protocol)
    rows = read_csv(path)
    if any(round(float(row["foreground_fraction"]) * size) != area
           for row, size, area in zip(rows, pixels, areas)):
        raise ValueError(f"Foreground pixels do not match the validation manifest: {path}")
    for field, column in ERROR_FIELDS.items():
        count = np.asarray([int(row[column]) for row in rows])
        limit = pixels - areas if column == "fp_pixels" else areas
        if not np.all((0 <= count) & (count <= limit)):
            raise ValueError(f"Invalid {column} in {path}")
        scores[field] = count / areas
    return scores


def error_scores(scores, subsets):
    return {name: {field: float(scores[field][indexes].mean()) for field in ERROR_FIELDS}
            for name, indexes in subsets.items()}


def error_deltas(scores, control, subsets):
    return error_scores({field: 100 * (scores[field] - control[field]) for field in ERROR_FIELDS}, subsets)


def describe(scores, protocol, subsets):
    return {**absolute_scores(scores, protocol), "normalized_errors": error_scores(scores, subsets)}


def summarize_combinations(run_root, reference_root, val_prompts, split_manifest, *, phase="screen", failed_runs=()):
    if phase not in {"screen", "confirm"}:
        raise ValueError(f"Unknown selection phase: {phase}")
    failures = set(failed_runs)
    if any(arm not in {*REFERENCE_ARMS, *ARM_ORDER} or seed not in SEEDS for arm, seed in failures):
        raise ValueError("A failed run must name a known arm and seed.")
    protocol = read_protocol(val_prompts, split_manifest)
    areas, pixels = read_areas(split_manifest, protocol)
    low_fill_ids = {protocol.keys[index][0] for index in protocol.low_fill}
    subsets = {
        "exact": protocol.exact,
        "jitter": protocol.rough,
        "low_fill_exact": np.asarray([i for i in protocol.exact if protocol.keys[i][0] in low_fill_ids]),
        "low_fill_jitter": protocol.low_fill,
    }
    loaded = {}

    def get_scores(arm, seed):
        key = arm, seed
        if key in failures:
            return None
        if key not in loaded:
            root = reference_root if seed == SEEDS[0] and arm in REFERENCE_ARMS else run_root
            path = root / "scores" / arm / str(seed) / "metrics.csv"
            if not path.is_file():
                raise ValueError(f"Missing score for {arm}:{seed}: {path}")
            loaded[key] = score_with_errors(path, protocol, areas, pixels)
        return loaded[key]

    first_seed = SEEDS[0]
    initial = {arm: get_scores(arm, first_seed) for arm in (*REFERENCE_ARMS, *ARM_ORDER)}
    baseline = initial["baseline"]
    if baseline is None:
        raise ValueError("The original E3 seed 42 score is required for screening.")

    screened = {}
    for arm in ARM_ORDER:
        scores = initial[arm]
        if scores is None:
            screened[arm] = {"status": "failed"}
            continue
        delta = compare(scores, baseline, protocol)
        item = {
            "status": "passes" if meets_guardrails(delta) else "below_gate",
            "changes_pp": delta,
            "scores": describe(scores, protocol, subsets),
            "normalized_error_changes_pp": error_deltas(scores, baseline, subsets),
        }
        members = CONSTITUENTS.get(arm)
        if members:
            missing = [member for member in members if initial[member] is None]
            if missing:
                item.update(status="missing_constituent", missing_constituents=missing)
            else:
                strongest = max(members, key=lambda member: initial[member]["dice"][protocol.rough].mean())
                margin = compare(scores, initial[strongest], protocol)["rough_dice"]
                item["against_best_constituent"] = {
                    "arm": strongest, "rough_dice_change_pp": margin,
                    "minimum_change_pp": COMBO_MIN_CHANGE_PP, "seed": first_seed,
                }
                if margin + EPS < COMBO_MIN_CHANGE_PP:
                    item["status"] = "below_gate"
        screened[arm] = item

    passing = [arm for arm in ARM_ORDER if screened[arm]["status"] == "passes"]
    shortlisted = sorted(passing, key=lambda arm: -screened[arm]["changes_pp"]["rough_dice"])[:1]
    result = {
        "phase": phase,
        "seeds": SEEDS,
        "validation": {
            "images": len(protocol.rough), "groups": int(len(np.unique(protocol.groups))),
            "low_fill_images": len(protocol.low_fill),
            "prompts_sha256": sha256(val_prompts.read_bytes()).hexdigest(),
            "split_manifest_sha256": sha256(split_manifest.read_bytes()).hexdigest(),
        },
        "arm_order": list(ARM_ORDER),
        "minimum_changes_pp": MIN_CHANGE_PP,
        "group_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "constituent_margin_checked_seeds": [first_seed],
        "failed_runs": [f"{arm}:{seed}" for arm, seed in sorted(failures)],
        "baseline_seed42": describe(baseline, protocol, subsets),
        "references_seed42": {arm: (describe(initial[arm], protocol, subsets) if initial[arm] is not None
                                   else {"status": "failed"}) for arm in REFERENCE_ARMS[1:]},
        "screening": screened,
        "shortlist": shortlisted,
        "screen_winner": shortlisted[0] if shortlisted else "baseline",
        "confirmation": {},
        "confirmed": [],
        "winner": "baseline",
        "error_definition": "Mean of each image's FP or FN pixels divided by its ground-truth foreground pixels.",
    }
    if phase == "screen" or not shortlisted:
        return result

    candidate, = shortlisted
    checked = confirm(candidate, get_scores, protocol)
    if "against_best_constituent" in screened[candidate]:
        checked["against_best_constituent"] = screened[candidate]["against_best_constituent"]
    if checked["status"] != "incomplete":
        checked["baseline_seed_scores"] = {}
        checked["seed_normalized_error_changes_pp"] = {}
        for seed in SEEDS:
            scores, control = get_scores(candidate, seed), get_scores("baseline", seed)
            checked["seed_scores"][str(seed)] = describe(scores, protocol, subsets)
            checked["baseline_seed_scores"][str(seed)] = describe(control, protocol, subsets)
            checked["seed_normalized_error_changes_pp"][str(seed)] = error_deltas(scores, control, subsets)
    result["confirmation"][candidate] = checked
    if checked["status"] == "confirmed":
        result.update(confirmed=[candidate], winner=candidate)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--val-prompts", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--phase", choices=("screen", "confirm"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--failed-run", action="append", default=[], type=failed_run)
    args = parser.parse_args()
    try:
        report = summarize_combinations(args.run_root, args.reference_root, args.val_prompts, args.split_manifest,
                                        phase=args.phase, failed_runs=args.failed_run)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Combination selection failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
