"""Verify full or partially completed six-arm runs; read-only, CPU, no inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from check import SUITE, EXP, LOCK, digest, ensure, read, rows
from trace_reference import trace_hash

ARMS = ("mixed", "boxes", "mask", "dual", "linear", "conv")
CONV = ("linear", "conv")
NAMES = {"linear": "LinearLoRA", "conv": "ConvLoRA"}
TRACE = read(Path(__file__).with_name("trace_reference.json"))
AUDIT = read(EXP / "期末提交/补充统计/独立审计/audit.json")
BASE = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
FIELDS = ("dataset", "image_id", "instance_id", "condition", "area_group")


def key(row):
    return tuple(row[field] for field in FIELDS)


def check_config(arm, cfg):
    ensure(cfg["arm"] == arm and cfg["seed"] == 42, "Unexpected arm or seed")
    ensure(cfg["base_sha256"] == BASE and cfg["sam_revision"] == "6fdee8f2727f4506cfbbe553e23b895e27956588",
           "Unexpected SAM base")
    ensure(cfg["weight_decay"] == .01 and cfg["train_precision"] == "bf16" and
           cfg["val_precision"] == "fp32", "Precision or optimizer changed")
    if arm in CONV:
        ensure(not cfg["pilot"] and cfg["budget"] == cfg["T_max"] == 3500 and
               cfg["val_limit"] is None and cfg["lr"] == 1e-4 and cfg["eta_min"] == 1e-5 and
               cfg["tf32"] is False, "Expected full matched 3500-step run")
        for field, expected in AUDIT["followup"]["conv"][arm].items():
            ensure(cfg[field] == expected, f"Initialization mismatch: {field}")
    else:
        ensure(not cfg["smoke"] and cfg["epochs"] == 3 and cfg["steps"] == 1000 and cfg["lr"] == 1e-5,
               "Expected full 3000-step replay")
        ensure(cfg["initial"] == AUDIT["weights"]["E3"]["sha256"] and cfg["input_hash"] == LOCK,
               "Unexpected E3 or replay manifest")


def check_trace(folder, arm, ep, history):
    if arm in CONV:
        records = read(folder / f"train_epoch_{ep}.json")
        raw_hash = sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
        ensure(len(records) == 700 and raw_hash == history["trace_sha256"] and history["steps"] == 700*ep,
               "Invalid training trace")
        for step, r in enumerate(records, (ep-1)*700+1):
            lr = 1e-5 + 9e-5 * (1 + math.cos(math.pi * (step-1)/3500)) / 2
            ensure(step == r["step"] and abs(lr - r["lr"]) < 1e-14, f"Wrong LR or step {step}")
        observed = trace_hash(("Kvasir", r["image_id"], "", "box", r["box"]) for r in records)
        expected = TRACE["linear"][ep-1]
    else:
        records = rows(folder / f"train_{ep}.csv")
        ensure(len(records) == 1000 and history["frozen_ok"], "Incomplete epoch or frozen weights changed")
        ensure(Counter(r["domain"] + "_" + r["kind"] for r in records) == history["samples"],
               "Wrong training counts")
        for step, r in enumerate(records, 1):
            total = float(r["loss"])
            ensure(int(r["step"]) == step and math.isfinite(total), f"Bad replay step {step}")
            if r["domain"] == "COCO" and arm in ("mask", "dual"):
                value = float(r["mask_loss"]) + (0.5 if arm == "dual" else 0.0) * float(r["feature_loss"])
                ensure(math.isclose(value, total, rel_tol=1e-6, abs_tol=1e-7), "Distillation weight changed")
            else:
                ensure(not r["mask_loss"] and not r["feature_loss"], "Unexpected distillation")
        observed = trace_hash((r["domain"], r["image_id"], r["instance_id"], r["kind"], json.loads(r["xy"]))
                              for r in records)
        expected = TRACE["mixed" if arm == "mixed" else "boxes"][ep-1]
    ensure(observed == expected, "Image order, instance, click or box changed")


def check_scores(table, ref, label, summary):
    ensure(len(table) == len(ref) == 1050 and {key(r) for r in table} == ref,
           "Missing, duplicated or unexpected validation rows")
    by_prompt = defaultdict(list)
    for r in table:
        ensure(r["model"] == label, "Model label changed")
        dice, iou = float(r["dice"]), float(r["iou"])
        ensure(0 <= iou <= 1 and abs(2*iou/(1+iou) - dice) < 1e-10, "Dice and IoU mismatch")
        by_prompt[r["dataset"] + "/" + r["condition"]].append(r)
        if r["dataset"] == "COCO" and r["area_group"] == "small":
            by_prompt["COCO_small/" + r["condition"]].append(r)
    ensure(summary.keys() == by_prompt.keys(), "Missing metric group")
    for name, records in by_prompt.items():
        ensure(summary[name]["n"] == len(records), f"Wrong sample count {name}")
        for m in (("dice", "iou", "boundary_iou") if name.startswith("Kvasir/") else ("dice", "iou")):
            values = [float(r[m]) for r in records]
            ensure(all(0 <= v <= 1 for v in values) and
                   abs(mean(values)*100 - summary[name][m + "_pct"]) < 1e-8, f"Bad mean {name} {m}")


def tensor_digest(path, cfg, epoch):
    """Optional CPU verification includes matching best weights even if serialization differs."""
    import torch
    torch.set_num_threads(1)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    ensure(obj["epoch"] == epoch and obj["config"] == cfg and obj["base_sha256"] == BASE and
           obj["sam_revision"] == cfg["sam_revision"], "Checkpoint metadata mismatch")
    state = obj["delta"]
    ensure(sum(t.numel() for t in state.values()) == (4208148 if cfg["arm"] == "conv" else 4205796),
           "Wrong parameter count")
    h = sha256()
    for k, t in sorted(state.items()):
        ensure(torch.isfinite(t).all().item(), f"Invalid parameters: {k}")
        h.update(k.encode() + b"\0" + t.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_arm(folder, arm, ref, tensors=False):
    if not (folder / "config.json").is_file():
        ensure(not (folder / "completed.json").exists(), "Completed run missing configuration")
        return {"status": "no_config"}, None
    config = read(folder / "config.json")
    check_config(arm, config)
    n = 5 if arm in CONV else 3
    history = read(folder / "history.json") if (folder / "history.json").is_file() else []
    ensure(len(history) <= n, "Too many epochs")
    hashes, weights = [], []
    for ep, h in enumerate(history, 1):
        ensure(ep == h["epoch"], "Epoch ordering")
        check_trace(folder, arm, ep, h)
        table = rows(folder / f"val_epoch_{ep}_per_sample.csv")
        check_scores(table, ref, f"{NAMES.get(arm, arm)}_ep{ep}", h["metrics"])
        hashes.append(digest(folder / f"epoch_{ep}.pt"))
        if tensors:
            weights.append(tensor_digest(folder / f"epoch_{ep}.pt", config, ep))
        if arm not in CONV:
            ensure(hashes[-1] == h["weight_hash"], "Archived weight hash mismatch")
    result = dict(status="incomplete", verified_epochs=len(history), required_epochs=n)
    if (folder / "completed.json").is_file():
        done = read(folder / "completed.json")
        ensure(len(history) == n and len(set(hashes)) == n, "Incomplete history or repeated checkpoint")
        if tensors:
            ensure(len(set(weights)) == n, "Repeated tensor content across epochs")
        if arm in CONV:
            winner = max(history, key=lambda h: h["metrics"]["Kvasir/jitter"]["dice_pct"])
            ep = winner["epoch"]
            ensure(not done["pilot"] and done["status"] == "complete" and done["steps"] == 3500 and
                   done["selected_epoch"] == ep and done["metrics"] == winner["metrics"], "Wrong selection")
            ensure(digest(folder / "best.pt") == done["selected_sha256"], "Selected weights changed")
            if tensors:
                ensure(tensor_digest(folder / "best.pt", config, ep) == weights[ep-1], "Wrong best tensors")
            ensure(digest(folder / "best_val_per_sample.csv") == digest(folder / f"val_epoch_{ep}_per_sample.csv"),
                   "Selected rows changed")
            result["selected_epoch"] = ep
        else:
            ensure(not done["smoke"] and done["epochs"] == 3 and done["arm"] == arm and
                   done["final"] == history[-1], "Replay completion differs from final epoch")
        result.update(status="verified", final_sha256=hashes[-1])
    return result, config


def audit(folder, arms, tensors=False):
    ref = {key(r) for r in rows(SUITE / "stage1_wise_ft/E0_per_sample.csv")}
    results, settings = {}, {}
    for arm in arms:
        try:
            result, cfg = check_arm(folder / arm, arm, ref, tensors)
            if cfg:
                family = "conv" if arm in CONV else "replay"
                shared = {k: v for k, v in cfg.items() if k not in {"arm", "trainable_params", "spatial_params"}}
                ensure(settings.setdefault(family, shared) == shared, "Different settings within comparison")
            results[arm] = result
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            results[arm] = {"status": "failed", "reason": str(exc)}
    complete = [arm for arm, v in results.items() if v["status"] == "verified"]
    return dict(all_six_verified=set(complete) == set(ARMS), tensors_checked=tensors, verified=complete, arms=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--partial", action="store_true", help="Report unfinished arms without failing on that alone")
    p.add_argument("--tensors", action="store_true", help="Also load each saved weight file on CPU")
    args = p.parse_args()
    result = audit(args.runs, args.arms, args.tensors)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if any(r["status"] == "failed" for r in result["arms"].values()):
        raise SystemExit(1)
    if not args.partial and set(result["verified"]) != set(args.arms):
        raise SystemExit(2)
