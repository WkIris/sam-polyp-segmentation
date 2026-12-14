"""Fixed, paired validation contrasts. Requires all six training records to pass the independent audit."""
import argparse
import csv
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".sam-work/followup_1212/full"
OUT = ROOT / "exports/期末提交/补充统计/新一轮对照"
SEED = 20261213
METRICS = (
    ("polyp", "Kvasir", "jitter", "dice", 150),
    ("edge", "Kvasir", "jitter", "boundary_iou", 150),
    ("wide", "Kvasir", "loose30", "dice", 150),
    ("object", "COCO", "jitter", "iou", 100),
    ("small", "COCO", "jitter", "iou", 42),
    ("point", "COCO", "point1", "iou", 100),
)
PAIRS = (
    ("mixed", "boxes", "point"), ("dual", "mask", "point"), ("conv", "linear", "edge"),
    ("mask", "boxes", None), ("dual", "boxes", None), ("conv_best", "linear_best", None),
)
NAMES = {"mixed":"框点混合", "boxes":"只用框", "dual":"双层蒸馏", "mask":"仅轮廓蒸馏",
         "conv":"卷积 LoRA", "linear":"普通 LoRA", "conv_best":"卷积最佳轮", "linear_best":"普通最佳轮"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def json_data(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load_metrics(path):
    q = list(rows(path))
    check(len(q) == 1050, "Require a complete validation suite")
    result = {}
    for name, domain, condition, metric, n in METRICS:
        bucket = [r for r in q if r["dataset"] == domain and r["condition"] == condition
                  and (name != "small" or r["area_group"] == "small")]
        table = {(r["image_id"], r["instance_id"]): float(r[metric])*100 for r in bucket}
        check(len(table) == len(bucket) == n and all(0<=v<=100 for v in table.values()),
              f"Missing, duplicate or invalid {name} entries")
        result[name] = table
    return result


def grouped(delta, group):
    delta = np.asarray(delta, dtype=np.float64)
    check(len(delta) == len(group) and len(group)>0 and np.isfinite(delta).all(), "Unpaired samples")
    _, index = np.unique(group, return_inverse=True)
    return np.bincount(index, weights=delta), np.bincount(index)


def bootstrap(delta, groups):
    values, sizes = grouped(delta, groups)
    g = len(values)
    r = np.random.default_rng(SEED)
    boot = np.empty(20000)
    for k in range(0, len(boot), 500):
        sample = r.integers(g, size=(500, g))
        boot[k:k+500] = values[sample].sum(1) / sizes[sample].sum(1)
    return np.quantile(boot, [.025, .975]).tolist()


def paired_p(delta, groups):
    totals, _ = grouped(delta, groups)
    observed = abs(totals.sum())
    if observed == 0:
        return 1.0
    r = np.random.default_rng(SEED + 1)
    extreme = 0
    for _ in range(100):
        signs = 2*r.integers(2, size=(1000, len(totals)), dtype=np.int8)-1
        perm = np.abs((totals[None, :]*signs).sum(1))
        extreme += int((perm >= observed - 1e-10).sum())
    return (1+extreme)/100001


def holm(p):
    p = np.asarray(p, float)
    check(np.all((p>=0) & (p<=1)), "Invalid p")
    order = np.argsort(p)
    adjusted = np.zeros_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted.tolist()


def compare(left, right, group, primary=False):
    ids = sorted(left)
    check(left.keys() == right.keys(), "Mismatched image/instance identifiers")
    a,b = [np.array([src[i] for i in ids]) for src in (left, right)]
    g = [group[i[0]] if group is not None else i[0] for i in ids]
    d = a-b
    lo, hi = bootstrap(d,g)
    return dict(n=len(d), groups=len(set(g)), a_pct=a.mean(), b_pct=b.mean(), delta_pp=d.mean(),
                low=lo, high=hi, better=int((d>0).sum()), same=int((d==0).sum()), worse=int((d<0).sum()),
                median_pp=float(np.median(d)), drop_top5_pp=np.sort(d)[:-5].mean() if len(d)>5 else None,
                p=paired_p(d,g) if primary else None, holm_p=None)


def validate(root):
    check_file = ROOT / "followup/audit/runs.py"
    cmd = [sys.executable, "-X", "utf8", "-B", str(check_file), "--runs", str(root), "--tensors"]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8")
    check(result.returncode == 0, result.stdout+result.stderr)
    report = json.loads(result.stdout)
    check(report["all_six_verified"], "Some arms did not pass audit")
    return report


def summarize(root, out):
    trace = validate(root)
    groups = {r["image_id"]: r["group_id"] for r in rows(ROOT/"exports/eLearning_阶段交接_20261129/splits/manifest.csv")
              if r["split"] == "val"}
    check(len(groups)==150 and len(set(groups.values()))==146, "Unexpected image groups")
    tables, curves, manifest, sample = {}, [], [], []
    for arm in ["boxes", "mixed", "mask", "dual", "linear", "conv"]:
        here = root/arm
        conv = arm in ("linear","conv")
        n = 5 if conv else 3
        for ep, hist in enumerate(json_data(here/"history.json"),1):
            p = here/f"val_epoch_{ep}_per_sample.csv"
            metrics = load_metrics(p)
            curves.append(dict(arm=arm, epoch=ep, steps=(700 if conv else 1000)*ep,
                               **{k: float(np.mean(list(v.values()))) for k,v in metrics.items()},
                               train_seconds=hist["train_seconds"],
                               peak_gib=hist.get("peak_gpu_gib",hist.get("peak_gib"))))
            manifest.append(dict(arm=arm, epoch=ep, file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            if ep==n:
                tables[arm]=metrics
                for r in rows(p):
                    sample.append({"arm":arm, **r})
        if conv:
            tables[arm+"_best"]=load_metrics(here/"best_val_per_sample.csv")
    contrasts = []
    primary = []
    for a,b,focus in PAIRS:
        for name, domain, condition, metric, n in METRICS:
            item = dict(arm=a, control=b, metric=name, primary=(name==focus),
                        **compare(tables[a][name], tables[b][name], groups if domain=="Kvasir" else None, name==focus))
            contrasts.append(item)
            if item["primary"]:
                primary.append(item)
    check(len(primary)==3 and len(curves)==22 and len(sample)==6300, "Unexpected number of results")
    for row,p in zip(primary,holm([x["p"] for x in primary])):
        row["holm_p"]=p
    out.mkdir(exist_ok=True, parents=True)
    save(out/"validated_epochs.csv", manifest)
    save(out/"paired.csv",contrasts)
    save(out/"curves.csv",curves)
    save(out/"six_models.csv",sample)
    dump(out/"audit.json",trace)
    dump(out/"primary.json",primary)
    print(json.dumps(primary, indent=2, ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--out", type=Path, default=OUT)
    args=p.parse_args()
    summarize(args.runs, args.out)
