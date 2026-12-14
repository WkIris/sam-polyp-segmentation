"""Audit the train/validation masks and frozen Kvasir prompts. No test images or inference."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, Path as ZipPath

import numpy as np
from PIL import Image
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "exports"
METRICS = EXPORT / "SAM_最后一轮验证_20261130/metrics"
SUPP = EXPORT / "期末提交/补充统计"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(data):
    with ZipFile(ROOT / "assets/KvasirSEG_data_splits_v1.zip") as bundle:
        bboxes = json.loads(bundle.read("sam_polyp/data/Kvasir-SEG/kavsir_bboxes.json"))
        splits = {k: bundle.read(f"sam_polyp/splits/{k}.txt").decode().splitlines()
                  for k in ("train", "val")}
        index = {row["image_id"]: row for row in csv.DictReader(io.StringIO(
            bundle.read("sam_polyp/splits/manifest.csv").decode("utf-8-sig")))
                 if row["split"] in splits}
    with ZipFile(ROOT / "assets/B_handoff_E4_replay_v20261130.zip") as bundle:
        prompts = {row["filename"]: row for row in
                   json.loads(bundle.read("prompts/val_boxes_v1.json"))["samples"]}
    assert len(index) == 850 and len(splits["train"]) == 700
    assert set(prompts) == set(splits["val"]) and len(prompts) == 150
    scores = {arm: {(r["image_id"], r["condition"]): r for r in
                    table(METRICS / arm / "metrics.csv")} for arm in ("E0", "E4")}
    for split, names in splits.items():
        for name in names:
            key = Path(name).stem
            assert index[key]["split"] == split
            for k in ("image", "mask"):
                digest = hashlib.sha256((data / (k + "s") / name).read_bytes()).hexdigest()
                assert digest == index[key][k + "_sha256"], name
                if split == "val":
                    assert digest == prompts[name][k + "_sha256"]
            with Image.open(io.BytesIO((data / "masks" / name).read_bytes())) as raw:
                gt = np.array(raw.convert("L")) >= 128
            y, x = np.where(gt)
            ids = label(gt, structure=np.ones((3, 3)))[0][y, x]
            sizes = np.bincount(ids)
            # Singletons are excluded only from region counts, never from scoring.
            keep = sizes > 1
            record = dict(split=split, image_id=key, dataset_boxes=len(bboxes[key]["bbox"]),
                          regions=int(keep.sum()), singletons=int((sizes == 1).sum()))
            if split == "val":
                assert list(prompts[name]["boxes"]["exact"]) == [
                    x.min(), y.min(), x.max()+1, y.max()+1]
                for condition in ("exact", "jitter"):
                    box = prompts[name]["boxes"][condition]
                    a, b, c, d = box
                    px = np.arange(gt.shape[1]) + .5
                    py = np.arange(gt.shape[0]) + .5
                    cols = (px >= a) & (px < c)
                    lines = (py >= b) & (py < d)
                    hit = lines[y] & cols[x]
                    counts = np.bincount(ids[hit], minlength=len(sizes))
                    assert condition != "exact" or hit.all()
                    p = condition + "_"
                    record[p + "xyxy"] = json.dumps(box)
                    record[p + "fg_coverage"] = hit.mean()
                    record[p + "background"] = 1 - hit.sum() / (cols.sum() * lines.sum())
                    record[p + "min_region"] = (counts[keep] / sizes[keep]).min()
                    record[p + "region_hits"] = " ".join(
                        f"{u}/{v}" for u, v in zip(counts[keep], sizes[keep]))
                    for arm, values in scores.items():
                        r = values[key, condition]
                        assert box == [float(r[k]) for k in ("x0", "y0", "x1", "y1")]
                        tp = len(x) - int(r["fn_pixels"])
                        dice = 2 * tp / (len(x) + tp + int(r["fp_pixels"]))
                        assert abs(dice - float(r["dice"])) < 1e-10
                        record[p + arm] = dice
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Kvasir-SEG directory; default: original split ZIP")
    parser.add_argument("--out", type=Path, default=SUPP / "提示框覆盖.csv")
    args = parser.parse_args()
    with (nullcontext(None) if args.data else
          ZipFile(ROOT / "assets/KvasirSEG_data_splits_v1.zip")) as bundle:
        data = args.data or (ZipPath(bundle) / "sam_polyp/data/Kvasir-SEG")
        records = list(audit(data))
    assert len({r["image_id"] for r in records}) == len(records) == 850
    for split in ("train", "val"):
        rows = [r for r in records if r["split"] == split]
        multi = [r for r in rows if r["regions"] > 1]
        print(split, len(rows), "multi-box", sum(r["dataset_boxes"] > 1 for r in rows),
              "multi-region", len(multi))
    print("jitter: min region coverage below 1, .5, and zero",
          *(sum(r["jitter_min_region"] < limit for r in rows) for limit in (1, .5)),
          sum(r["jitter_min_region"] == 0 for r in rows))
    for subset in (rows, multi):
        for cond in ("exact", "jitter"):
            v = np.array([[r[cond + "_E0"], r[cond + "_E4"]] for r in subset])
            print(len(v), cond, v.mean(0)*100, "E4 wins", sum(v[:, 1] > v[:, 0]),
                  "ties", sum(v[:, 1] == v[:, 0]))
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[-1].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
