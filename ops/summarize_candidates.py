"""Apply the single-pass continuation and loose-box validation protocols."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from ops.summarize_trials import (
    BOOTSTRAP_REPLICATES, EPS, METRICS, MIN_CHANGE_PP, SEEDS, absolute_scores,
    confirm, read_csv, read_protocol, read_scores, row_key,
)


STRESS_CONDITIONS = ("loose15", "loose30")
STRESS_MIN_CHANGE_PP = {"pressure_dice": 1.0, "exact_dice": -0.5, "jitter_dice": -0.5}


def stress_protocol(path, canonical):
    keys = [row_key(row) for row in read_csv(path)]
    conditions = {key[2] for key in keys}
    pressure = set(STRESS_CONDITIONS)
    if conditions not in (pressure, pressure | {"exact", "jitter"}):
        raise ValueError("Expected both loose15 and loose30, optionally with the standard exact/jitter prompts.")
    samples = {key[:2] for key in canonical.keys}
    for condition in conditions:
        subset = [key for key in keys if key[2] == condition]
        if len(subset) != len(samples) or {key[:2] for key in subset} != samples:
            raise ValueError(f"Expected matching validation images and one stress prompt each for {condition}.")
        if condition in {"exact", "jitter"} and set(subset) != {key for key in canonical.keys if key[2] == condition}:
            raise ValueError(f"The {condition} boxes in the stress manifest differ from the canonical boxes.")
    return SimpleNamespace(keys=keys)


def read_verified_score(root, directory, arm, seed, protocol):
    folder = root / directory / arm / str(seed)
    path = folder / "metrics.csv"
    if not path.is_file():
        raise ValueError(f"Missing required {directory} score for {arm}:{seed}: {path}")
    score = read_scores(path, protocol)
    receipt_file = folder / "score_verified.json"
    if not receipt_file.is_file():
        raise ValueError(f"Missing {directory} score receipt for {arm}:{seed}: {receipt_file}")
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    digest = receipt.get("weights_sha256", "")
    if receipt.get("rows") != len(protocol.keys) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError(f"Invalid row count or weight hash in {directory} receipt for {arm}:{seed}.")
    if any(receipt[name] != 1 for name in ("mask_passes", "passes") if name in receipt):
        raise ValueError(f"Expected a single-pass score for {arm}:{seed} in {directory}.")
    return score, {
        "metrics": path.relative_to(root).as_posix(),
        "metrics_sha256": sha256(path.read_bytes()).hexdigest(),
        "score_receipt": receipt_file.relative_to(root).as_posix(),
        "receipt": receipt,
    }


def pressure_check(seeds, get_canonical, get_stress, canonical, pressure):
    indexes = {name: np.asarray([i for i, row in enumerate(pressure.keys) if row[2] == name])
               for name in STRESS_CONDITIONS}
    seed_changes, seed_scores = {}, {}
    for seed in seeds:
        scored = {}
        for arm in ("continued", "loose"):
            canon = absolute_scores(get_canonical(arm, seed), canonical)
            stress = get_stress(arm, seed)
            scored[arm] = {name: canon[name] for name in ("exact", "jitter")}
            scored[arm].update({name: {metric: float(stress[metric][subset].mean()) for metric in METRICS}
                                for name, subset in indexes.items()})
        delta = {name + "_dice": 100 * (scored["loose"][name]["dice"] - scored["continued"][name]["dice"])
                 for name in ("exact", "jitter", *STRESS_CONDITIONS)}
        delta["pressure_dice"] = float(np.mean([delta[name + "_dice"] for name in STRESS_CONDITIONS]))
        seed_changes[str(seed)] = delta
        seed_scores[str(seed)] = scored
    means = {name: float(np.mean([d[name] for d in seed_changes.values()])) for name in delta}
    checks = {name: means[name] + EPS >= threshold for name, threshold in STRESS_MIN_CHANGE_PP.items()}
    return {
        "status": "passes" if all(checks.values()) else "below_gate",
        "candidate": "loose", "reference": "continued",
        "seed_changes_pp": seed_changes, "seed_scores": seed_scores,
        "mean_changes_pp": means, "checks": checks, "minimum_changes_pp": STRESS_MIN_CHANGE_PP,
    }


def summarize_candidates(root, *, phase="screen"):
    if phase not in ("screen", "confirm"):
        raise ValueError(f"Unknown candidate evaluation phase: {phase}")
    root = Path(root)
    val_prompts, val_groups, stress_prompts = (root / name for name in ("val_prompts.csv", "val_groups.csv", "stress_prompts.csv"))
    canonical = read_protocol(val_prompts, val_groups)
    pressure = stress_protocol(stress_prompts, canonical)
    canonical_loaded, stress_loaded = {}, {}
    receipts = {name: {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
                for name, path in (("val_prompts", val_prompts), ("val_groups", val_groups), ("stress_prompts", stress_prompts))}
    receipts.update(scores={}, stress_scores={})

    def get_canonical(arm, seed):
        key = arm, seed
        if key not in canonical_loaded:
            score, proof = read_verified_score(root, "scores", arm, seed, canonical)
            canonical_loaded[key] = score
            receipts["scores"].setdefault(arm, {})[str(seed)] = proof
        return canonical_loaded[key]

    def get_stress(arm, seed):
        key = arm, seed
        if key not in stress_loaded:
            get_canonical(arm, seed)
            score, proof = read_verified_score(root, "stress_scores", arm, seed, pressure)
            canonical_digest = receipts["scores"][arm][str(seed)]["receipt"]["weights_sha256"]
            if proof["receipt"]["weights_sha256"].lower() != canonical_digest.lower():
                raise ValueError(f"Canonical and pressure weight hashes differ for {arm}:{seed}.")
            stress_loaded[key] = score
            receipts["stress_scores"].setdefault(arm, {})[str(seed)] = proof
        return stress_loaded[key]

    def canonical_pair(candidate, reference):
        paired = confirm(candidate, lambda arm, seed: get_canonical(reference if arm == "baseline" else arm, seed), canonical)
        return {"candidate": candidate, "reference": reference, **paired}

    continued = canonical_pair("continued", "e3")
    combo = canonical_pair("combo", "e3")
    screen = pressure_check(SEEDS[:1], get_canonical, get_stress, canonical, pressure)
    continue_to_control = continued["status"] == "confirmed"
    continue_loose = screen["status"] == "passes"
    canonical_report = {
        "combo_vs_e3": combo,
        "continued_vs_e3": continued,
        "minimum_changes_pp": MIN_CHANGE_PP,
        "group_bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }
    stress_report = {"screen": screen, "classification": "pending" if continue_loose else "below_gate"}
    matched = phase == "confirm" and continue_to_control
    if matched:
        canonical_report["e3_continued_vs_e3"] = canonical_pair("e3_continued", "e3")
        canonical_report["continued_vs_e3_continued"] = {
            **canonical_pair("continued", "e3_continued"), "diagnostic_only": True,
        }
    if phase == "confirm" and continue_loose:
        repeat = pressure_check(SEEDS, get_canonical, get_stress, canonical, pressure)
        loose = canonical_pair("loose", "e3")
        canonical_report["loose_vs_e3"] = loose
        stress_report["confirmation"] = repeat
        if repeat["status"] == "passes":
            stress_report["classification"] = "all_conditions" if loose["status"] == "confirmed" else "pressure_only"
        else:
            stress_report["classification"] = "below_gate"

    scores = {}
    for (arm, seed), scored in canonical_loaded.items():
        scores.setdefault(arm, {})[str(seed)] = absolute_scores(scored, canonical)
    canonical_report["scores"] = scores
    return {
        "phase": phase, "seeds": SEEDS,
        "validation": {"images": len(canonical.rough), "groups": int(len(np.unique(canonical.groups))),
                       "low_fill_images": len(canonical.low_fill), "standard_rows": len(canonical.keys),
                       "stress_rows": len(pressure.keys)},
        "continue_to_control": continue_to_control,
        "continue_loose": continue_loose,
        "canonical": canonical_report,
        "stress": stress_report,
        "controls": {
            "continued": {"primary_reference": "e3", "calibration_reference": "e3_continued",
                          "matched_control_requested": continue_to_control, "matched_control_available": matched,
                          "calibration_diagnostic_only": True},
            "loose": {"stress_reference": "continued", "canonical_reference": "e3",
                      "screen_seeds": list(SEEDS[:1]),
                      "pressure_confirmation_seeds": list(SEEDS) if "confirmation" in stress_report else []},
        },
        "receipts": receipts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("screen", "confirm"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = summarize_candidates(args.run_root, phase=args.phase)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Candidate summary failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
