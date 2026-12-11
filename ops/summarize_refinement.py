"""Compare a second SAM mask pass with its one-pass control and original E3."""

from functools import lru_cache

import numpy as np

from ops.summarize_combinations import describe, read_areas, score_with_errors
from ops.summarize_trials import EPS, SEEDS, compare, confirm, meets_guardrails, read_protocol


MATCHED_MIN_PP = 0.20
FROZEN = {"e3_refined": "e3_once", "combo_refined": "combo_once"}
WARM = {"warm_refined": "warm_control"}


def check_candidate(arm, matched, baseline, scores, protocol, *, screen_only=False):
    seeds = SEEDS[:1] if screen_only else SEEDS
    if screen_only:
        changes = compare(scores((arm, 42)), scores((baseline, 42)), protocol)
        result = {"status": "passes" if meets_guardrails(changes) else "below_gate",
                  "mean_changes_pp": changes}
    else:
        result = confirm(arm, lambda name, seed: scores((baseline if name == "baseline" else name, seed)), protocol)
    paired_gains = {str(seed): compare(scores((arm, seed)), scores((matched, seed)), protocol)["rough_dice"]
                    for seed in seeds}
    matched_mean = float(np.mean(list(paired_gains.values())))
    result.update(matched=matched, matched_rough_dice_seed_changes_pp=paired_gains,
                  matched_rough_dice_mean_pp=matched_mean,
                  passes=result["status"] in {"passes", "confirmed"} and matched_mean + EPS >= MATCHED_MIN_PP)
    return result


def summarize_refinement(root, *, phase):
    if phase not in {"frozen", "warm_screen", "warm_confirm"}:
        raise ValueError(f"Unknown phase: {phase}")
    manifest = root / "val_groups.csv"
    protocol = read_protocol(root / "val_prompts.csv", manifest)
    areas, pixels = read_areas(manifest, protocol)
    subsets = {"exact": protocol.exact, "jitter": protocol.rough, "low_fill_jitter": protocol.low_fill}

    @lru_cache(None)
    def scores(key):
        arm, seed = key
        return score_with_errors(root / "scores" / arm / str(seed) / "metrics.csv", protocol, areas, pixels)

    candidates = FROZEN if phase == "frozen" else WARM
    screen_only = phase == "warm_screen"
    results = {arm: check_candidate(arm, matched, "e3_once", scores, protocol, screen_only=screen_only)
               for arm, matched in candidates.items()}
    eligible = [arm for arm, result in results.items() if result["passes"]]
    winner = max(eligible, key=lambda arm: results[arm]["mean_changes_pp"]["rough_dice"], default="e3_once")
    absolute = {}
    for source in sorted((root / "scores").glob("*/*/metrics.csv")):
        arm, seed = source.parent.parent.name, int(source.parent.name)
        absolute.setdefault(arm, {})[str(seed)] = describe(scores((arm, seed)), protocol, subsets)
    return {"phase": phase, "winner": winner, "eligible": eligible, "candidates": results,
            "scores": absolute, "validation_images": len(protocol.rough), "low_fill_images": len(protocol.low_fill),
            "groups": len(np.unique(protocol.groups))}
