"""Check the paired-box consistency and crop candidates on fixed validation prompts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ops.summarize_candidates import STRESS_CONDITIONS, read_verified_score, stress_protocol
from ops.summarize_combinations import read_areas
from ops.summarize_trials import (
    BOOTSTRAP_REPLICATES, COMBO_MIN_CHANGE_PP, EPS, METRICS, MIN_CHANGE_PP, SEEDS,
    bootstrap_interval, compare, read_csv, read_protocol,
)


MAIN_CONTROLS = {"pair_consistency": "pair_control", "crop": "continued"}
PRESSURE_CONTROLS = ("pair_control", "loose")
PRESSURE_MIN_CHANGE_PP = {"pressure_dice": 0.50, "exact_dice": -0.50, "jitter_dice": -0.50,
                          "large_loose30_recall": -1.00}
SCORE_FIELDS = METRICS + ("recall", "precision", "fp_over_gt", "fn_over_gt")


def measurement(root, tree, arm, seed, protocol, areas, pixels):
    scores, proof = read_verified_score(root, tree, arm, seed, protocol)
    rows = read_csv(root / proof["metrics"])
    if any(round(float(row["foreground_fraction"]) * size) != foreground
           for row, size, foreground in zip(rows, pixels, areas)):
        raise ValueError(f"Ground-truth area differs from the manifest for {arm}:{seed} in {tree}.")
    fp = np.asarray([int(row["fp_pixels"]) for row in rows])
    fn = np.asarray([int(row["fn_pixels"]) for row in rows])
    if not np.all((0 <= fp) & (fp <= pixels - areas) & (0 <= fn) & (fn <= areas)):
        raise ValueError(f"Invalid error pixel count for {arm}:{seed} in {tree}.")
    tp = areas - fn
    scores.update(recall=tp / areas, fp_over_gt=fp / areas, fn_over_gt=fn / areas,
                  precision=np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0))
    return scores, proof


def means(scores, indexes):
    return {metric: float(scores[metric][indexes].mean()) for metric in SCORE_FIELDS}


def paired_means(changes):
    return {name: float(np.mean([row[name] for row in changes.values()]))
            for name in next(iter(changes.values()))}


def thresholds_met(values, thresholds):
    return {name: values[name] + EPS >= target for name, target in thresholds.items()}


def main_comparison(arm, control, seeds, get_score, protocol):
    changes, per_image = {}, []
    for seed in seeds:
        trial, reference = (get_score("scores", name, seed) for name in (arm, control))
        changes[str(seed)] = compare(trial, reference, protocol)
        per_image.append(trial["dice"][protocol.rough] - reference["dice"][protocol.rough])
    averages = paired_means(changes)
    thresholds = MIN_CHANGE_PP if control == "e3" else {"rough_dice": COMBO_MIN_CHANGE_PP}
    checks = thresholds_met(averages, thresholds)
    report = {"seed_changes_pp": changes, "mean_changes_pp": averages, "minimum_changes_pp": thresholds,
              "checks": checks}
    if len(seeds) > 1:
        interval = bootstrap_interval(np.mean(per_image, axis=0), protocol.groups)
        report["rough_dice_bootstrap_95ci_pp"] = interval
        checks["paired_interval_excludes_zero"] = interval[0] > 0
        if control == "e3":
            gains = [delta["rough_dice"] for delta in changes.values()]
            checks["at_least_two_improved_seeds"] = sum(gain > 0 for gain in gains) >= 2
            checks["worst_seed_at_least_minus_0_50_pp"] = min(gains) + EPS >= -0.50
    return report


def pressure_comparison(arm, control, seeds, get_score, canonical, stress_indexes, large_stress):
    changes, per_image = {}, []
    for seed in seeds:
        trial_base, control_base = (get_score("scores", name, seed) for name in (arm, control))
        trial, reference = (get_score("stress_scores", name, seed) for name in (arm, control))
        differences = trial["dice"] - reference["dice"]
        by_margin = [differences[stress_indexes[name]] for name in STRESS_CONDITIONS]
        per_image.append(np.mean(by_margin, axis=0))
        canonical_diff = trial_base["dice"] - control_base["dice"]
        changes[str(seed)] = {
            "pressure_dice": float(100 * per_image[-1].mean()),
            **{name + "_dice": float(100 * delta.mean()) for name, delta in zip(STRESS_CONDITIONS, by_margin)},
            "exact_dice": float(100 * canonical_diff[canonical.exact].mean()),
            "jitter_dice": float(100 * canonical_diff[canonical.rough].mean()),
            "large_loose30_recall": float(100 * (trial["recall"] - reference["recall"])[large_stress].mean()),
        }
    averages = paired_means(changes)
    checks = thresholds_met(averages, PRESSURE_MIN_CHANGE_PP)
    report = {"seed_changes_pp": changes, "mean_changes_pp": averages,
              "minimum_changes_pp": PRESSURE_MIN_CHANGE_PP, "checks": checks}
    if len(seeds) > 1:
        interval = bootstrap_interval(np.mean(per_image, axis=0), canonical.groups)
        report["pressure_dice_bootstrap_95ci_pp"] = interval
        checks["paired_interval_excludes_zero"] = interval[0] > 0
    return report


def summarize_zoom_pair(root, *, phase="screen"):
    if phase not in ("screen", "confirm"):
        raise ValueError(f"Unknown validation phase: {phase}")
    root = Path(root)
    val_prompts, val_groups, stress_prompts = (root / name for name in ("val_prompts.csv", "val_groups.csv", "stress_prompts.csv"))
    canonical = read_protocol(val_prompts, val_groups)
    stress = stress_protocol(stress_prompts, canonical)
    protocols = {"scores": canonical, "stress_scores": stress}
    areas_and_pixels = {tree: read_areas(val_groups, protocol) for tree, protocol in protocols.items()}
    foreground = {row["image_id"]: float(row["foreground_fraction"]) for row in read_csv(val_groups) if row["split"] == "val"}
    rough_ids = [canonical.keys[i][:2] for i in canonical.rough]
    large = np.asarray([foreground[image_id] >= .30 for image_id, _ in rough_ids])
    if not np.any(large):
        raise ValueError("Large-mask recall requires validation images with a foreground fraction of at least 0.30.")
    stress_lookup = {key[:3]: i for i, key in enumerate(stress.keys)}
    # Align the two stress margins to the same image order as the bootstrap groups.
    stress_indexes = {label: np.asarray([stress_lookup[(*sample, label)] for sample in rough_ids])
                      for label in STRESS_CONDITIONS}
    large_stress = stress_indexes["loose30"][large]
    subsets = {
        "scores": {"exact": canonical.exact, "jitter": canonical.rough,
                   "low_fill_jitter": canonical.low_fill, "large_jitter": canonical.rough[large]},
        "stress_scores": {**stress_indexes, "large_loose30": large_stress},
    }

    receipts = {name: {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
                for name, path in (("val_prompts", val_prompts), ("val_groups", val_groups), ("stress_prompts", stress_prompts))}
    receipts.update(scores={}, stress_scores={}, training={})
    measured = {}

    def get_score(tree, arm, seed):
        key = tree, arm, seed
        if key not in measured:
            score, proof = measurement(root, tree, arm, seed, protocols[tree], *areas_and_pixels[tree])
            if tree == "stress_scores":
                get_score("scores", arm, seed)
                canonical_hash = receipts["scores"][arm][str(seed)]["receipt"]["weights_sha256"]
                if proof["receipt"]["weights_sha256"].lower() != canonical_hash.lower():
                    raise ValueError(f"Canonical and stress weight hashes differ for {arm}:{seed}.")
            else:
                training = root / "training" / arm / str(seed) / "training_verified.json"
                if training.is_file():
                    receipts["training"].setdefault(arm, {})[str(seed)] = {
                        "path": training.relative_to(root).as_posix(),
                        "sha256": sha256(training.read_bytes()).hexdigest(),
                    }
            measured[key] = score
            receipts[tree].setdefault(arm, {})[str(seed)] = proof
        return measured[key]

    def available(tree, arm, seed):
        folder = root / tree / arm / str(seed)
        return (folder / "metrics.csv").is_file() and (folder / "score_verified.json").is_file()

    def branch(arm, track, seeds):
        if track == "main":
            references = ("e3", MAIN_CONTROLS[arm])
            against = {control: main_comparison(arm, control, seeds, get_score, canonical) for control in references}
        else:
            against = {control: pressure_comparison(arm, control, seeds, get_score, canonical, stress_indexes, large_stress)
                       for control in PRESSURE_CONTROLS}
        passing = all(all(field["checks"].values()) for field in against.values())
        return {"status": "passes" if passing else "below_gate", "seeds": list(seeds), "against": against}

    # All seed-42 candidate and control standard scores are part of the screen.
    for arm in ("e3", "continued", "loose", "pair_control", *MAIN_CONTROLS):
        get_score("scores", arm, SEEDS[0])
        if available("stress_scores", arm, SEEDS[0]):
            get_score("stress_scores", arm, SEEDS[0])
    decision = {arm: {"main": branch(arm, "main", SEEDS[:1])} for arm in MAIN_CONTROLS}
    decision["pair_consistency"]["pressure"] = branch("pair_consistency", "pressure", SEEDS[:1])
    decision["crop"]["pressure"] = {"status": "not_applicable"}
    eligible = [arm for arm, decisions in decision.items() if any(item["status"] == "passes" for item in decisions.values())]
    if phase == "confirm":
        for arm in eligible:
            for track, report in decision[arm].items():
                initial = report["status"]
                if initial == "not_applicable":
                    continue
                if track == "main":
                    required = [("scores", name) for name in (arm, "e3", MAIN_CONTROLS[arm])]
                else:
                    required = [(tree, name) for tree in protocols for name in (arm, *PRESSURE_CONTROLS)]
                ready = all(available(tree, name, seed) for tree, name in required for seed in SEEDS[1:])
                if initial == "passes" or ready:
                    report = branch(arm, track, SEEDS)
                    if initial != "passes":
                        report["status"] = "below_gate"
                report["screen_status"] = initial
                decision[arm][track] = report

    scores = {}
    for (tree, arm, seed), row in measured.items():
        scores.setdefault(arm, {}).setdefault(str(seed), {}).update(
            {label: means(row, indexes) for label, indexes in subsets[tree].items()},
        )
    return {
        "phase": phase, "eligible_arms": eligible, "decision": decision, "scores": scores,
        "validation": {
            "images": len(canonical.rough), "groups": int(len(np.unique(canonical.groups))),
            "low_fill_images": len(canonical.low_fill), "large_images": int(large.sum()),
            "standard_rows": len(canonical.keys), "stress_rows": len(stress.keys),
            "group_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "receipts": receipts,
        "error_definition": "Recall, precision and FP/FN divided by ground-truth foreground are computed per image before averaging.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--phase", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = summarize_zoom_pair(args.run_root, phase=args.phase)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Zoom and paired-box summary failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
