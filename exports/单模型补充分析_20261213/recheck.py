"""Explore three independent single-click predictions per image. No model selection or test data."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
STATS = ROOT / "exports/期末提交/补充统计"
DATA = STATS / "新一轮对照"
ARMS = ("boxes", "mixed")
SEED = 20261213


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(dataset, name, unit, scores, groups):
    """scores is [arm, image]. Resample matched groups, weighting each image equally."""
    names, idx = np.unique(groups, return_inverse=True)
    n = len(names)
    delta = 100 * (scores[1] - scores[0])
    sums = np.bincount(idx, weights=delta)
    sizes = np.bincount(idx)
    draw = np.random.default_rng(SEED).integers(n, size=(20000, n))
    draws = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(dataset=dataset, measure=name, unit=unit, images=len(delta), groups=n,
                boxes=100 * scores[0].mean(), mixed=100 * scores[1].mean(),
                delta_pp=delta.mean(), low_pp=lo, high_pp=hi,
                higher=int((delta > 0).sum()), lower=int((delta < 0).sum()),
                equal=int((delta == 0).sum()))


def distances(ids, clicks, groups):
    manifest = ROOT / "exports/eLearning_阶段交接_20261129/splits/manifest.csv"
    val = {r["image_id"]: r for r in read(manifest) if r["split"] == "val"}
    require(set(ids) == set(val), "Expected only Kvasir validation images")
    result = []
    with ZipFile(ROOT / "assets/KvasirSEG_data_splits_v1.zip") as archive:
        for image_id, points, group in zip(ids, clicks, groups):
            row = val[image_id]
            require(row["group_id"] == group, "Similarity group mismatch")
            raw = archive.read("sam_polyp/" + row["mask_path"])
            require(hashlib.sha256(raw).hexdigest() == row["mask_sha256"], image_id)
            with Image.open(io.BytesIO(raw)) as img:
                fg = np.asarray(img.convert("L")) >= 128
            dist = distance_transform_edt(fg)
            require(all(0 <= y < fg.shape[0] and 0 <= x < fg.shape[1] and fg[y, x]
                        for x, y in points), image_id)
            x, y = points[0]
            require(dist[y, x] == dist.max(), "Unexpected deepest point")
            result.append([dist[y, x] for x, y in points[1:]])
    return np.asarray(result)


def main():
    rows = read(DATA / "polyp_click_samples.csv") + read(DATA / "natural_samples.csv")
    checks = {(r["dataset"], r["image_id"], r["arm"], r["condition"]): r
              for r in read(DATA / "six_models.csv") if r["arm"] in ARMS}
    summary, images = [], []
    for dataset, unit, n, g in (("Kvasir", "dice", 150, 146), ("COCO", "iou", 100, 100),
                                ("Pet", "iou", 111, 37)):
        records = [r for r in rows if r["dataset"] == dataset and r["model"] in ARMS]
        table = {(r["image_id"], r["model"]): r for r in records}
        ids = sorted({i for i, a in table})
        require(len(ids) == n and len(records) == len(table) == 2*n, dataset)
        groups = [table[i, "boxes"]["group"] for i in ids]
        require(len(set(groups)) == g, "Group count")
        for i in ids:
            for field in ("box", "clicks", "group"):
                require(table[i, "boxes"][field] == table[i, "mixed"][field], (field, i))
        clicks = [json.loads(table[i, "boxes"]["clicks"]) for i in ids]
        require(all(len(p) == 4 and len(set(map(tuple, p[1:]))) == 3 for p in clicks), dataset)

        def scores(key):
            out = np.array([[float(table[i, a][key]) for i in ids] for a in ARMS])
            require(np.all((out >= 0) & (out <= 1)), key)
            return out

        random = np.stack([scores(f"rand{k}") for k in (1, 2, 3)], axis=2)
        require(np.allclose(random.mean(2), scores("random_" + unit), atol=1e-12, rtol=0),
                "Click mean mismatch")
        metrics = {"box": scores("box_" + unit), "deepest": scores("point_" + unit),
                   "mean3": random.mean(2), "min3": random.min(2), "range3": np.ptp(random, axis=2)}
        if dataset != "Pet":
            for key, cond in (("box", "jitter"), ("deepest", "point1")):
                ref = [[float(checks[dataset, i, a, cond][unit]) for i in ids] for a in ARMS]
                require(np.allclose(metrics[key], ref, atol=1e-12, rtol=0), key)
        if dataset == "Kvasir":
            d = distances(ids, clicks, groups)
            # Select only by mask geometry. Break distance ties by the original sample order.
            for key, ranks in (("nearest3", d.argmin(1)), ("farthest3", d.argmax(1))):
                metrics[key] = random[:, np.arange(n), ranks]
            metrics["near_minus_far"] = metrics["nearest3"] - metrics["farthest3"]
        for name, values in metrics.items():
            scale = "pp" if name in ("range3", "near_minus_far") else unit + "_pct"
            summary.append(summarize(dataset, name, scale, values, groups))
        for j, i in enumerate(ids):
            record = dict(dataset=dataset, image_id=i, group=groups[j], unit=unit,
                          random_clicks_xy=json.dumps(clicks[j][1:]),
                          distance_to_background_px=json.dumps(d[j].tolist()) if dataset == "Kvasir" else "",
                          wins_among_3=int((random[1, j] > random[0, j]).sum()))
            for a, arm in enumerate(ARMS):
                for k, val in enumerate(random[a, j], 1):
                    record[f"{arm}_rand{k}"] = val
                for name in ("box", "deepest", "mean3", "min3", "range3", "nearest3", "farthest3"):
                    record[f"{arm}_{name}"] = metrics[name][a, j] if name in metrics else ""
            images.append(record)
        print(dataset, "wins at all three positions", np.all(random[1] > random[0], axis=1).sum())
        if dataset == "COCO":
            box, point = (np.sign(metrics[k][1] - metrics[k][0]) for k in ("box", "deepest"))
            print("COCO rows point +/0/-, columns box +/0/-",
                  [[int(((point == p) & (box == b)).sum()) for b in (1, 0, -1)] for p in (1, 0, -1)])
    save("逐图复核.csv", images)
    save("汇总.csv", summary)
    for row in summary:
        print("{dataset} {measure} {boxes:.2f} -> {mixed:.2f} ({delta_pp:+.2f}, "
              "{low_pp:+.2f} to {high_pp:+.2f}), higher/lower/equal {higher}/{lower}/{equal}".format(**row))


if __name__ == "__main__":
    main()
