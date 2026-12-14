"""Recompute paired intervals from archived validation and external results only."""
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np

OUT = Path(__file__).resolve().parent
EXPORTS = OUT.parents[1]
BASE = EXPORTS / "opt_suite_20261211"
MATCH = EXPORTS / "SAM_E4最后一轮_20261202/validation"
SEED, REPS = 20261212, 20000
K, C = "Kvasir", "COCO"
EXTERNAL = {"CVC-ClinicDB": 123, "CVC-ColonDB": 76, "ETIS-LaribPolypDB": 196}
E4, LOOSE, CONV = "E4_sealed", "E4_loose", "ConvLoRA"
DIST, GATE, CONTROL = "E4_distill_ep3", "MoE_EmbHard_E4Loose", "matched_control"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    groups = {r["image_id"]: r["group_id"]
              for r in read(EXPORTS / "eLearning_阶段交接_20261129/splits/manifest.csv")
              if r["split"] == "val"}
    check(len(groups) == 150 and len(set(groups.values())) == 146, "Unexpected validation groups")
    rows = defaultdict(dict)
    sources = [
        *(BASE / f"stage1_wise_ft/{name}_per_sample.csv" for name in ("E0", "E3", E4, LOOSE)),
        BASE / f"stage2_domain_moe/{GATE}_per_sample.csv",
        BASE / "stage3_distill/val_epoch_3_per_sample.csv",
        BASE / "stage4_conv_lora/best_val_per_sample.csv",
        BASE / "stage5_ood_and_figures/ood_per_sample.csv",
        MATCH / "matched_control.csv",
    ]
    for path in sources:
        for row in read(path):
            name = row.get("model", CONTROL)
            if name == "ConvLoRA_ep5":
                name = CONV
            key = (row["image_id"], row.get("instance_id", ""))
            subset = rows[name, row["dataset"], row["condition"]]
            check(key not in subset, f"Duplicate {key} in {path}")
            subset[key] = row
    # Validate that the later run used the same loose and sealed scores as the matched archive.
    for name, file in ((LOOSE, "loose.csv"), (E4, "sealed_e4.csv")):
        for r in read(MATCH / file):
            other = rows[name, r["dataset"], r["condition"]][r["image_id"], r["instance_id"]]
            check(all(float(r[m]) == float(other[m]) for m in ("dice", "iou")), "Archive mismatch")
    return rows, groups


def interval(delta, group_ids):
    # Preserve per-image weighting when a sampled group contains several images.
    _, inverse = np.unique(group_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    means = np.empty(REPS)
    for start in range(0, REPS, 500):
        out = means[start:start + 500]
        picks = rng.integers(len(sums), size=(len(out), len(sums)))
        out[:] = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return len(sums), *np.quantile(means, [0.025, 0.975])


def paired(rows, groups, ds, a, b, condition, metric, small=False):
    left, right = (rows[name, ds, condition] for name in (a, b))
    expected = {K: 150, C: 100, **EXTERNAL}[ds]
    check(left.keys() == right.keys() and len(left) == expected, f"Unpaired: {ds}, {a}, {b}")
    check(len({k[0] for k in left}) == expected, f"Non-unique image IDs in {ds}")
    check(all(left[k].get("area_group") == right[k].get("area_group") for k in left), "Area mismatch")
    keys = sorted(k for k in left if not small or left[k]["area_group"] == "small")
    check(not small or len(keys) == 42, "Expected 42 small COCO instances")
    ids = [groups[k[0]] if ds == K else k[0] for k in keys]
    x, y = np.array([[float(subset[k][metric]) for k in keys] for subset in (left, right)])
    check(((0 <= x) & (x <= 1) & (0 <= y) & (y <= 1)).all(), "Invalid score")
    delta = (x - y) * 100
    n, lo, hi = interval(delta, ids)
    return dict(dataset=ds, subset="small" if small else "all", condition=condition, metric=metric,
                model_A=a, model_B=b, pairs=len(keys), units=n, A_pct=x.mean()*100, B_pct=y.mean()*100,
                delta_pp=delta.mean(), low95_pp=lo, high95_pp=hi, better=int(sum(delta > 0)),
                worse=int(sum(delta < 0)), equal=int(sum(delta == 0)))


def comparisons(rows, groups):
    for a, b in ((E4, "E0"), (DIST, LOOSE), (GATE, "E0"), (E4, "E3")):
        for prompt, small in (("jitter", False), ("jitter", True), ("point1", False)):
            yield paired(rows, groups, C, a, b, prompt, "iou", small)
    for a, b in ((LOOSE, CONTROL), (LOOSE, E4), (DIST, LOOSE), (CONV, "E3"), (E4, "E0")):
        for prompt in ("jitter", "loose30"):
            yield paired(rows, groups, K, a, b, prompt, "dice")
    yield paired(rows, groups, K, CONV, "E3", "jitter", "boundary_iou")
    yield paired(rows, groups, K, LOOSE, CONTROL, "loose15", "dice")
    for ds in EXTERNAL:
        for a, prompt in ((LOOSE, "jitter"), (LOOSE, "loose30"), (CONV, "jitter")):
            yield paired(rows, groups, ds, a, E4, prompt, "dice")


def routing(rows):
    for prompt in ("exact", "jitter", "point1"):
        m, ref, loose = (rows[name, C, prompt] for name in (GATE, "E0", LOOSE))
        check(m.keys() == ref.keys() == loose.keys() and len(m) == 100, "Missing routing rows")
        wrong = {k for k in m if float(m[k]["gate_prob"]) >= 0.5}
        check(len(wrong) == 1, "Unexpected misrouting count")
        check(all(float(m[k]["iou"]) == float((loose if k in wrong else ref)[k]["iou"])
                  for k in m), "Router disagrees with selected model")
        key, = wrong
        x, y = float(m[key]["iou"])*100, float(ref[key]["iou"])*100
        yield dict(image_id=key[0], instance_id=key[1], area_group=m[key]["area_group"],
                   gate_prob=float(m[key]["gate_prob"]), condition=prompt, E0_iou_pct=y,
                   routed_iou_pct=x, change_pp=x-y, mean_change_pp=(x-y)/len(m))


def save(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        for row in records:
            writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == "__main__":
    data, group_ids = load()
    results, errors = list(comparisons(data, group_ids)), list(routing(data))
    save("paired_stats.csv", results)
    save("routing_case.csv", errors)
    print(f"{len(results)} paired estimates, {len(errors)} prompts for one routing error.")
