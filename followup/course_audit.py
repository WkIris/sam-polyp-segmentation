"""Independent CPU checks for the 4 x 3 replay runs. No test receipts, test pixels or inference."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

if __package__:
    from . import course_queue
else:
    import course_queue

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / ".sam-work/e4_final_round_20261202/project"
SEEDS = (42, 2026, 3407)
ARMS = ("normal", "boxes", "mixed", "joint")
ARCHIVED = {(42, "boxes"), (42, "mixed")}
K, C = "Kvasir", "COCO"
BASE = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
LOCK = "250bfaa77441f2c5e7b5fb1565d407739d77f201798d8d4f800d71638ed13d05"
E3 = "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990"
REV = "6fdee8f2727f4506cfbbe553e23b895e27956588"
TRAINERS = {True: "a4eb20d9f0deecd8fd4d3b6208280c3600aa9a07499d3b6987c8406b576e795d",
            False: "d2820acc116bcbb5d0aca59fa17ba419e3dab4396bf05cdf1032f3e48df18f48"}
FIELDS = ("dataset", "image_id", "instance_id", "condition", "area_group")
METRICS = {"polyp": ("Kvasir/jitter", "dice_pct"), "edge": ("Kvasir/jitter", "boundary_iou_pct"),
           "wide": ("Kvasir/loose30", "dice_pct"), "polyp_point": ("Kvasir/point1", "dice_pct"),
           "object": ("COCO/jitter", "iou_pct"), "small": ("COCO_small/jitter", "iou_pct"),
           "point": ("COCO/point1", "iou_pct")}


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def hashed(obj):
    return sha256(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def generator(key):
    return Random(int.from_bytes(sha256(key.encode()).digest()[:8], "big"))


def boxes(mask, exact, ds, i, a, seed, epoch):
    """Replay deterministic continuous-coordinate rules without the trainer or its imports."""
    w, h = mask.shape[::-1]
    x0, y0, x1, y1 = exact
    sizes = (x1-x0, y1-y0) * 2
    rng = generator(f"42:train:{seed}:{epoch}:{ds}:{i}:{a}")
    jitter = [max(0., min(float(limit), edge+rng.uniform(-.1, .1)*size))
              for edge, size, limit in zip(exact, sizes, (w, h, w, h))]
    if not mask[math.floor(jitter[1]):math.ceil(jitter[3]), math.floor(jitter[0]):math.ceil(jitter[2])].any():
        jitter = exact
    loose = jitter
    if ds == K:
        rng = generator(f"e4-kvasir-loose-v1:{seed}:{epoch}:{i}")
        if rng.random() < .25:
            loose = [max(0., min(float(limit), edge+sign*rng.uniform(.10, .25)*size))
                     for edge, size, sign, limit in zip(exact, sizes, (-1, -1, 1, 1), (w, h, w, h))]
    return jitter, loose


def make_reference(project):
    lockfile = project / "baseline/retention_inputs_v1.json"
    check(sha(lockfile) == LOCK, "Original input lock changed")
    references = read(lockfile)

    def checked(rel):
        path = project / rel
        check(path.resolve().is_relative_to(project) and sha(path) == references[rel], rel)
        return path

    train = defaultdict(list)
    val = set()
    prompts = {}
    used = set()
    for split, cname, origin in (("train", "replay", "train2017"), ("val", "val", "val2017")):
        kfiles = checked(f"splits/{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        coco = read(checked(f"data/COCO-mini-v1/{cname}.json"))["samples"]
        check((len(kfiles), len(coco)) == ((700, 300) if split == "train" else (150, 100)), split)
        items = [(K, Path(f).stem, "", f"data/Kvasir-SEG/images/{f}", f"data/Kvasir-SEG/masks/{f}", "")
                 for f in kfiles]
        for row in coco:
            i, a = row["image_id"], row["annotation_id"]
            check(row["source_split"] == origin, f"COCO origin {i}")
            items.append((C, str(i), str(a), f"data/COCO-mini-v1/images/{origin}/{i:012}.jpg",
                          f"data/COCO-mini-v1/masks/{i:012}_{a}.png", row["area_group"]))
        if split == "val":
            check([r["filename"] for r in read(checked("prompts/val_boxes_v1.json"))["samples"]] == kfiles,
                  "Unexpected validation prompts")
        for ds, i, a, img, msk, area in items:
            check((ds, i) not in used, f"Duplicate train/validation image {ds} {i}")
            used.add((ds, i))
            with Image.open(checked(img)) as im, Image.open(checked(msk)) as mask:
                check(im.size == mask.size, f"Mismatched size {i}")
                fg = np.asarray(mask.convert("L")) >= 128
            check(fg.any(), f"Empty target {i}")
            if split == "val":
                if ds == C:
                    pixels = int(fg.sum())
                    check(area == ("small" if pixels < 1024 else "medium" if pixels < 9216 else "large"), i)
                conds = ("exact", "jitter", "point1") + (("loose15", "loose30") if ds == K else ())
                val.update((ds, i, a, cond, area) for cond in conds)
                continue
            train[ds].append((ds, i, a))
            ys = np.flatnonzero(fg.any(1))
            xs = np.flatnonzero(fg.any(0))
            exact = list(map(float, [xs[0], ys[0], xs[-1]+1, ys[-1]+1]))
            if ds == C:
                py, px = divmod(int(distance_transform_edt(fg).argmax()), fg.shape[1])
                prompts["point", i] = [float(px), float(py)]
            for seed in SEEDS:
                for ep in (1, 2, 3):
                    prompts[seed, ep, i] = boxes(fg, exact, ds, i, a, seed, ep)
    check(len(val) == 1050 and len(used) == 1250, "Incomplete reference population")
    return train, prompts, val


def expected(train, prompts, seed, arm, ep):
    k, c = train[K].copy(), train[C].copy()
    order = Random(f"{seed}:order:{ep}")
    order.shuffle(k)
    order.shuffle(c)
    items = k+c
    order.shuffle(items)
    ids = sorted(i for ds, i, a in c)
    Random(f"points-v1:{seed}").shuffle(ids)
    on_point = set(ids[(ep-1) % 2::2])
    for ds, i, a in items:
        jitter, loose = prompts[seed, ep, i]
        changed = ds == K and arm != "normal" and jitter != loose
        if ds == C and arm == "joint":
            yield ds, i, a, "both", prompts["point", i], jitter, changed
        elif ds == C and arm == "mixed" and i in on_point:
            yield ds, i, a, "point", prompts["point", i], None, changed
        else:
            yield ds, i, a, "box", loose if changed else jitter, None, changed


def verify_training(rows, training, seed, arm, ep, hist):
    check(len(rows) == 1000, "Missing training rows")
    counts = Counter()
    trace, losses, paired = [], [], []
    loose = 0
    for j, (r, row) in enumerate(zip(rows, expected(*training, seed, arm, ep), strict=True), 1):
        ds, i, a, kind, xy, other, changed = row
        check((int(r["step"]), r["domain"], r["image_id"], r["instance_id"], r["kind"]) ==
              (j, ds, i, a, kind), f"Wrong training order or kind at step {j}")
        check(json.loads(r["xy"]) == xy and not r.get("mask_loss") and not r.get("feature_loss"),
              f"Prompt or supervision mismatch at step {j}")
        loss = float(r["loss"])
        check(math.isfinite(loss) and loss >= 0, f"Invalid loss at step {j}")
        if kind == "both":
            check(json.loads(r["paired_box"]) == other, f"Paired box mismatch at step {j}")
            b, p = float(r["box_loss"]), float(r["point_loss"])
            check(all(math.isfinite(v) and v >= 0 for v in (b, p)) and
                  math.isclose(loss, (b+p)/2, rel_tol=1e-7, abs_tol=1e-9), f"Joint loss mismatch at step {j}")
            paired.append((b, p, loss))
        else:
            check(not any(r.get(f) for f in ("paired_box", "box_loss", "point_loss")), f"Unexpected pair {j}")
        counts[f"{ds}_{kind}"] += 1
        loose += int(changed)
        trace.append((ds, i, a, kind, xy, other))
        losses.append(loss)
    check(dict(counts) == hist["samples"] and counts[K+"_box"] == 700, "Training counts mismatch")
    details = dict(steps=len(rows), decoder_calls=len(rows)+len(paired), samples=dict(counts),
                   loose_changed=loose, loss_mean=mean(losses), trace_sha256=hashed(trace),
                   order_sha256=hashed([t[:3] for t in trace]))
    if paired:
        check(len(paired) == 300 and arm == "joint", "Incomplete dual supervision")
        details["joint"] = dict(zip(("box_mean", "point_mean", "combined_mean"), map(mean, zip(*paired))))
    return details


def verify_scores(rows, val, label, hist):
    check(len(rows) == len(val) and {tuple(r[k] for k in FIELDS) for r in rows} == val,
          "Validation population, prompt condition or area changed")
    groups = defaultdict(list)
    for r in rows:
        ds, condition = r["dataset"], r["condition"]
        dice, iou = float(r["dice"]), float(r["iou"])
        check(r["model"] == label and 0 <= dice <= 1 and 0 <= iou <= 1 and
              abs(dice-2*iou/(1+iou)) < 1e-10, f"Bad Dice/IoU {r['image_id']}")
        check((0 <= float(r["boundary_iou"]) <= 1) if ds == K else r["boundary_iou"] == "",
              f"Invalid boundary IoU {r['image_id']}")
        groups[f"{ds}/{condition}"].append(r)
        if ds == C and r["area_group"] == "small":
            groups[f"COCO_small/{condition}"].append(r)
    check(groups.keys() == hist.keys() and len(groups) == 11, "Missing validation metrics")
    scores = {}
    for key, group in groups.items():
        n = 150 if key.startswith(K) else 42 if key.startswith("COCO_small") else 100
        check(hist[key]["n"] == n == len(group), f"Wrong count {key}")
        cols = ("dice", "iou") + (("boundary_iou",) if key.startswith(K) else ())
        scores[key] = {m+"_pct": 100*mean(float(r[m]) for r in group) for m in cols}
        check(set(hist[key]) == set(scores[key]) | {"n"} and
              all(abs(hist[key][m]-v) < 1e-8 for m, v in scores[key].items()), f"Wrong mean {key}")
    return {metric: scores[group][column] for metric, (group, column) in METRICS.items()}


def tensors(state, schema):
    check(state.keys() == schema.keys() and sum(t.numel() for t in state.values()) == 4205796,
          "Unexpected parameter names or count")
    h = {"image_encoder": sha256(), "mask_decoder": sha256()}
    for key, t in sorted(state.items()):
        check(t.shape == schema[key].shape and t.dtype == torch.float32 and bool(torch.isfinite(t).all()),
              f"Invalid weight tensor {key}")
        head = key.split(".")[1]
        h[head].update(key.encode() + b"\0")
        h[head].update(t.contiguous().numpy().tobytes())
    return {key: v.hexdigest() for key, v in h.items()}


def audit(args):
    torch.set_num_threads(1)
    project = args.project.resolve()
    initial = project / "handoffs/20261129_A/outputs/E3/best.pt"
    check(sha(initial) == E3 and sha(args.base) == BASE, "Changed E3 or SAM")
    schema = torch.load(initial, map_location="cpu", weights_only=True)["delta"]
    start = tensors(schema, schema)
    train, prompts, val = make_reference(project)
    config_ref = dict(smoke=False, steps=1000, epochs=3, selection="fixed last epoch",
                      initial=E3, input_hash=LOCK, base_sha256=BASE, sam_revision=REV,
                      train_precision="bf16", val_precision="fp32", lr=1e-5, weight_decay=0.01,
                      model_code=sha(ROOT/"sam_polyp/model.py"), trainer=sha(project/"baseline/train_matched.py"),
                      distill_code=sha(ROOT/"opt_suite_20261211/run_stage3_distill.py"))
    reports, orders, unique, device = {}, {}, set(), None
    errors = []
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{seed}_{arm}"
            folder = course_queue.locate(seed, arm, args.runs, args.old)
            result = reports[name] = dict(status="missing", epochs=[])
            try:
                completed = (folder / "completed.json").exists()
                if not (folder / "config.json").exists():
                    check(not completed and not (folder / "history.json").exists(), "Missing configuration")
                    continue
                result["status"] = "partial"
                cfg = read(folder/"config.json")
                legacy = (seed, arm) in ARCHIVED and folder == args.old / arm
                expected_cfg = dict(config_ref, seed=seed, arm=arm, script=TRAINERS[legacy])
                if not legacy:
                    expected_cfg["co_prompt"] = arm == "joint"
                env = {k: cfg[k] for k in ("torch", "gpu", "cuda")}
                if device is None:
                    device = env
                check(env == device and cfg == {**expected_cfg, **env}, "Changed replay settings or environment")
                hist = read(folder / "history.json") if (folder / "history.json").exists() else []
                check(len(hist) <= 3, "Extra epochs")
                previous = start
                for ep, entry in enumerate(hist, 1):
                    check(entry["epoch"] == ep and entry["frozen_ok"] is True, "Bad epoch or frozen weights flag")
                    check(all(math.isfinite(entry[f]) and entry[f] > 0 for f in ("train_seconds", "peak_gib")),
                          "Invalid runtime or peak memory")
                    train_file = folder / f"train_{ep}.csv"
                    val_file = folder / f"val_epoch_{ep}_per_sample.csv"
                    row = verify_training(read_csv(train_file), (train, prompts), seed, arm, ep, entry)
                    check(orders.setdefault((seed, ep), row["order_sha256"]) == row["order_sha256"],
                          "Different order within the same seed")
                    scores = verify_scores(read_csv(val_file), val, f"{arm}_ep{ep}", entry["metrics"])
                    saved = folder / f"epoch_{ep}.pt"
                    digest = sha(saved)
                    check(digest == entry["weight_hash"], f"Weight hash mismatch {ep}")
                    obj = torch.load(saved, map_location="cpu", weights_only=True)
                    delta = obj.pop("delta")
                    check(obj == dict(experiment="E3", variant="standard", run_label=arm, config=cfg, epoch=ep,
                                      base_sha256=BASE, sam_revision=REV), f"Checkpoint metadata {ep}")
                    now = tensors(delta, schema)
                    del delta
                    check(all(now[k] != previous[k] for k in now) and tuple(now.values()) not in unique,
                          "Repeated tensors or missing LoRA/decoder update")
                    unique.add(tuple(now.values()))
                    previous = now
                    row.update(epoch=ep, scores_pct=scores, validation_rows=len(val), weights_sha256=digest,
                               tensors_sha256=now, train_sha256=sha(train_file), val_sha256=sha(val_file),
                               train_seconds=entry["train_seconds"], peak_gib=entry["peak_gib"])
                    result["epochs"].append(row)
                if completed:
                    done = read(folder/"completed.json")
                    check(len(hist) == 3 and done == dict(smoke=False, arm=arm, epochs=3, final=hist[-1]),
                          "Invalid completion record or final epoch")
                    result["status"] = "verified"
            except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, EOFError) as exc:
                error = f"{name} after {len(result['epochs'])} verified epochs: {exc}"
                errors.append(error)
                result.update(status="failed", reason=error)
    validated = [v for v in reports.values() if v["status"] == "verified"]
    epochs = [r for result in reports.values() for r in result["epochs"]]
    totals = {k: sum(r[k] for r in epochs) for k in ("steps", "decoder_calls", "validation_rows")}
    totals.update(verified_runs=len(validated), verified_epochs=len(epochs),
                  paired_losses=sum(r["samples"].get("COCO_both", 0) for r in epochs))
    complete = len(validated) == 12
    comparisons = {}
    if complete:
        check(totals == dict(verified_runs=12, verified_epochs=36, steps=36000, decoder_calls=38700,
                             paired_losses=2700, validation_rows=37800), "Invalid complete counts")
        for arm, ctrl in (("boxes", "normal"), ("mixed", "boxes"), ("joint", "mixed"), ("joint", "boxes")):
            group = comparisons[f"{arm}-{ctrl}"] = {}
            for metric in METRICS:
                diffs = {}
                for seed in SEEDS:
                    x, y = [reports[f"{seed}_{a}"]["epochs"][-1]["scores_pct"][metric] for a in (arm, ctrl)]
                    diffs[str(seed)] = x-y
                group[metric] = dict(delta_pp=diffs, mean_pp=mean(diffs.values()), sd_pp=stdev(diffs.values()),
                                     positive=sum(d > 0 for d in diffs.values()),
                                     negative=sum(d < 0 for d in diffs.values()))
    return dict(all_verified=complete, errors=errors, totals=totals, environment=device, inputs=config_ref,
                comparisons=comparisons, runs=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--base", type=Path, default=ROOT/"exports/sam_vit_b_01ec64.pth")
    parser.add_argument("--runs", type=Path, default=course_queue.RUNS)
    parser.add_argument("--old", type=Path, default=course_queue.OLD)
    parser.add_argument("--partial", action="store_true", help="Accept missing runs; check only committed epochs")
    parser.add_argument("--out", type=Path, help="Optional audit JSON, otherwise write full JSON to stdout")
    args = parser.parse_args()
    report = audit(args)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text+"\n", encoding="utf-8")
        print(report["totals"])
    else:
        print(text)
    if report["errors"]:
        print("\n".join(report["errors"]), file=sys.stderr)
        return 1
    return 0 if args.partial or report["all_verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
