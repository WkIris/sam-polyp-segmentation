"""Rebuild independent SHA-256 references for the seed-42 six-arm training schedules."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from check import ROOT, SPLIT, LOCK, digest, git_digest, ensure, read, split_check


def trace_hash(records):
    # Hash only the sample order and prompts, never model responses or losses.
    fields = [[ds, str(i), str(a), kind, [round(float(v), 8) for v in xy]]
              for ds, i, a, kind, xy in records]
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def make(project):
    import numpy as np
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    assignment, _ = split_check()
    lock_path = project / "baseline/retention_inputs_v1.json"
    ensure(digest(lock_path) == LOCK, "Unexpected data lock")
    lock = read(lock_path)
    for rel in ("baseline/evaluate_sam.py", "data/COCO-mini-v1/replay.json", "splits/train.txt"):
        ensure(digest(project / rel) == lock[rel], "Changed " + rel)
    ensure(git_digest(ROOT / "ops/e4_loose_prompts.py") ==
           "9cef451278d1829a09e654fd81e924a190ef4b886d214276bd023920447f103c", "Historical loose rule")
    sys.path[:0] = [str(ROOT), str(project / "baseline")]
    from evaluate_sam import make_boxes
    from ops.e4_loose_prompts import replay_training_box
    train = (SPLIT / "splits/train.txt").read_text(encoding="utf-8-sig").splitlines()
    k = [("Kvasir", Path(n).stem, "") for n in train]
    c = [("COCO", str(r["image_id"]), str(r["annotation_id"]))
         for r in read(project / "data/COCO-mini-v1/replay.json")["samples"]]
    ensure(len(k) == 700 and len(c) == 300 and all(assignment[i] == "train" for _, i, _ in k), "Train IDs")
    points = sorted(i for _, i, _ in c)
    random.Random("points-v1:42").shuffle(points)
    lookup = {}
    for ds, i, a in k + c:
        rel = (f"data/Kvasir-SEG/masks/{i}.jpg" if ds == "Kvasir" else
               f"data/COCO-mini-v1/masks/{int(i):012}_{a}.png")
        ensure(digest(project / rel) == lock[rel], rel)
        with Image.open(project / rel) as mask:
            truth = np.asarray(mask.convert("L")) >= 128
        if ds == "COCO":
            y, x = np.unravel_index(np.argmax(distance_transform_edt(truth)), truth.shape)
            lookup["point", i] = (ds, i, a, "point", [float(x), float(y)])
        for ep in range(1, 6 if ds == "Kvasir" else 4):
            boxes = make_boxes(truth, f"train:42:{ep}:{ds}:{i}:{a}")
            jitter = boxes["jitter"]
            if ds == "Kvasir":
                lookup["linear", ep, i] = (ds, i, a, "box", jitter)
            if ep <= 3:
                box = replay_training_box(ds.lower(), jitter, boxes["exact"], truth.shape[::-1],
                                          seed=42, epoch=ep, image_id=i)
                lookup["boxes", ep, i] = (ds, i, a, "box", box)
    result = {"seed": 42, "linear": [], "boxes": [], "mixed": []}
    for ep in range(1, 6):
        order = k.copy()
        random.Random(f"conv_lora:42:order:{ep}").shuffle(order)
        result["linear"].append(trace_hash(lookup["linear", ep, i] for _, i, _ in order))
        if ep <= 3:
            kk, cc = k.copy(), c.copy()
            rng = random.Random(f"42:order:{ep}")
            rng.shuffle(kk)
            rng.shuffle(cc)
            order = kk + cc
            rng.shuffle(order)
            click_ids = set(points[(ep - 1) % 2::2])
            boxes = [lookup["boxes", ep, i] for _, i, _ in order]
            mixed = [lookup["point", r[1]] if r[1] in click_ids else r for r in boxes]
            result["boxes"].append(trace_hash(boxes))
            result["mixed"].append(trace_hash(mixed))
    return result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    text = json.dumps(make(args.project.resolve()), indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf8")
    print(text, end="")
