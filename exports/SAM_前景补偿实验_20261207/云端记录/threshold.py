"""Compare two frozen E4 models at cross-fitted, recall-matched operating points."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


PINNED = {
    "base": "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    "control": "768eca546b22c6414d68359aeb02d3b902767b29c41116d8f07c56dcd8610401",
    "loose": "c5dc500a9d8cc201e2e3d8917801760ffcad333e8a810138dbcbc18527848a8b",
    "groups": "ab01cbf65f33830d72e2f8bc54b9b9d68dfa73d717087d4a4e7dae9f83521899",
    "prompts": "fd9b9d84021fd6466dbf622e13a027973de185997bc5da9639bbaf8d2e49e9ac",
}
CONDITIONS = ("jitter", "loose30")
# Fixed before reading predictions. These are native SAM logits (zero = probability 0.5).
GRID = np.arange(-240, 241, dtype=np.float32) / 20
ZERO = int(np.flatnonzero(GRID == 0)[0])
METRICS = ("recall", "precision", "dice", "fp_per_gt")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"File differs from the frozen input: {path}")


def divide(a, b):
    """Assign zero precision if the model predicts an empty mask."""
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b != 0)


def scores(tp, fp, gt):
    return np.stack((divide(tp, gt), divide(tp, tp + fp), divide(2 * tp, tp + fp + gt),
                     divide(fp, gt)), axis=-1)


def operating_counts(logits, truth, thresholds):
    if logits.dtype != np.float32 or logits.shape != truth.shape or not np.isfinite(logits).all():
        raise ValueError("Expected finite FP32, original-image logits")
    pos, neg = np.sort(logits[truth]), np.sort(logits[~truth])
    if not len(pos):
        raise ValueError("Empty target mask in Kvasir")
    return len(pos) - pos.searchsorted(thresholds, side="right"), len(neg) - neg.searchsorted(thresholds, side="right")


def split_folds(groups):
    """Distribute whole groups using a fixed hash, independent of labels and scores."""
    def key(g):
        return hashlib.sha256(f"threshold-e4-v1:{g}".encode()).digest()
    return {group: i % 2 for i, group in enumerate(sorted(set(groups), key=key))}


def load_validation(args):
    manifest = args.project / "prompts/val_boxes_v1.json"
    check_file(manifest, PINNED["prompts"])
    check_file(args.groups, PINNED["groups"])
    records = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    with args.groups.open(encoding="utf-8-sig", newline="") as stream:
        val_rows = [r for r in csv.DictReader(stream) if r["split"] == "val"]
    groups = {r["image_id"]: r["group_id"] for r in val_rows}
    ids = [Path(r["filename"]).stem for r in records]
    if len(ids) != 150 or len(set(groups.values())) != 146 or set(ids) != set(groups) or len(groups) != len(val_rows):
        raise ValueError("Expected 150 frozen val images and 146 distinct groups")
    folds = split_folds(groups.values())
    if args.smoke:
        keep = {next(g for g in folds if folds[g] == k) for k in (0, 1)}
        records = [r for r in records if groups[Path(r["filename"]).stem] in keep]
    return records, groups, folds


def infer(args, records, arm):
    import torch
    from PIL import Image
    from sam_polyp.evaluate import load_for_inference
    from segment_anything import SamPredictor
    from e4_loose_prompts import stress_boxes

    predictor = SamPredictor(load_for_inference(args.base, getattr(args, arm), torch.device("cuda")).sam.eval())
    thresholds = GRID if arm == "control" else GRID[ZERO:ZERO + 1]
    shape = (len(records), len(CONDITIONS), len(thresholds))
    tp, fp = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
    gt_pixels = np.empty(len(records), dtype=np.int32)
    root = args.project / "data/Kvasir-SEG"
    with torch.inference_mode():
        for i, r in enumerate(records):
            name = r["filename"]
            im_path, gt_path = root / "images" / name, root / "masks" / name
            if arm == "control":
                check_file(im_path, r["image_sha256"])
                check_file(gt_path, r["mask_sha256"])
            with Image.open(im_path) as im:
                image = np.array(im.convert("RGB"))
                size = im.size
            with Image.open(gt_path) as mask:
                truth = np.asarray(mask.convert("L")) >= 128
            if list(size) != r["size"] or truth.shape != image.shape[:2]:
                raise ValueError(f"Misaligned input: {name}")
            gt_pixels[i] = truth.sum()
            boxes = r["boxes"] | stress_boxes(r["boxes"]["exact"], size)
            predictor.set_image(image)
            for j, condition in enumerate(CONDITIONS):
                logits = predictor.predict(box=np.array(boxes[condition], dtype=np.float32),
                                           multimask_output=False, return_logits=True)[0][0]
                tp[i, j], fp[i, j] = operating_counts(logits, truth, thresholds)
            if (i + 1) % 25 == 0:
                print(f"{arm}: {i + 1}/{len(records)}", flush=True)
    return tp, fp, gt_pixels


def pick_threshold(control_recall, target_recall):
    """Break ties by distance to zero, then by smaller logit."""
    errors = np.abs(control_recall - target_recall)
    indices = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-12, rtol=0))
    return min(indices.tolist(), key=lambda q: (abs(GRID[q]), GRID[q]))


def heldout_scores(tp, fp, loose_tp, loose_fp, gt, fold_ids):
    control = scores(tp, fp, gt[:, None])
    loose = scores(loose_tp, loose_fp, gt)
    tuned_ix = np.empty(len(gt), dtype=int)
    receipts = []
    for heldout in (0, 1):
        train = fold_ids != heldout
        if not train.any() or train.all():
            raise ValueError("Both cross-fitting folds must have images")
        mean_control = control[train, :, 0].mean(axis=0)
        target = float(loose[train, 0].mean())
        chosen = pick_threshold(mean_control, target)
        tuned_ix[~train] = chosen
        receipts.append(dict(heldout_fold=heldout, calibration_images=int(train.sum()),
                             heldout_images=int((~train).sum()), selected_logit=float(GRID[chosen]),
                             probability=float(1 / (1 + np.exp(-float(GRID[chosen])))),
                             calibration_target_recall=target, calibration_control_recall=float(mean_control[chosen]),
                             edge_of_grid=chosen in (0, len(GRID) - 1)))
    values = dict(control_default=control[:, ZERO], control_tuned=control[np.arange(len(gt)), tuned_ix],
                  loose_default=loose)
    return values, tuned_ix, receipts


def analyze(args, records, groups, folds, ca, cb):
    tp, fp, gt = ca
    lt, lf, gt2 = cb
    if not np.array_equal(gt, gt2):
        raise ValueError("Arms scored different GT")
    ids = [Path(r["filename"]).stem for r in records]
    fold_ids = np.array([folds[groups[i]] for i in ids])
    image_groups = np.array([groups[i] for i in ids])
    results, all_rows = {}, []
    for j, condition in enumerate(CONDITIONS):
        values, chosen, receipts = heldout_scores(tp[:, j], fp[:, j], lt[:, j, 0], lf[:, j, 0], gt, fold_ids)
        metrics = {arm: dict(zip(METRICS, vals.mean(axis=0).tolist())) for arm, vals in values.items()}
        residuals = values["loose_default"] - values["control_tuned"]
        for rec in receipts:
            mask = fold_ids == rec["heldout_fold"]
            rec["heldout_groups"] = int(len(set(image_groups[mask])))
            rec["heldout_control_tuned_minus_loose_recall_pp"] = float(-100 * residuals[mask, 0].mean())
        results[condition] = dict(
            folds=receipts, macro_metrics=metrics,
            loose_minus_control_tuned_pp=dict(zip(METRICS, (100 * residuals.mean(axis=0)).tolist())),
        )
        for i, image_id in enumerate(ids):
            q = chosen[i]
            all_rows.append(dict(image_id=image_id, condition=condition, group_id=groups[image_id],
                                 heldout_fold=int(fold_ids[i]), gt_pixels=int(gt[i]), control_logit=float(GRID[q]),
                                 control_tuned_tp=int(tp[i,j,q]), control_tuned_fp=int(fp[i,j,q]),
                                 control_default_tp=int(tp[i,j,ZERO]), control_default_fp=int(fp[i,j,ZERO]),
                                 loose_default_tp=int(lt[i,j,0]), loose_default_fp=int(lf[i,j,0])))
    with (args.output / "paired.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    np.savez_compressed(args.output / "grid_counts.npz", thresholds=GRID, ids=ids, conditions=CONDITIONS,
                        group_ids=image_groups, heldout_folds=fold_ids, gt_pixels=gt, control_tp=tp,
                        control_fp=fp, loose_default_tp=lt[:,:,0], loose_default_fp=lf[:,:,0])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "base", "control", "loose", "groups", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Use one group per fold; never a formal estimate")
    args = parser.parse_args()
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        parser.error("Set NVIDIA_TF32_OVERRIDE=0 before startup")
    if args.output.exists():
        parser.error("Use a new output directory")
    for key in ("base", "control", "loose"):
        check_file(getattr(args, key), PINNED[key])
    records, groups, folds = load_validation(args)
    sys.path[:0] = [str(args.project / "baseline"), str(args.project / "handoffs/20261129_A")]
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    ca = infer(args, records, "control")
    cb = infer(args, records, "loose")
    results = analyze(args, records, groups, folds, ca, cb)
    summary = dict(status="smoke" if args.smoke else "complete", images=len(records), split="Kvasir validation",
                   source_sha256=PINNED, script_sha256=file_sha(Path(__file__)), fold_rule="sha256(threshold-e4-v1:group), alternating group ranks",
                   protocol="condition-specific control threshold chosen for closest macro recall to loose at logit zero using only the opposite fold; macro mean over held-out images",
                   thresholds="strictly greater than logit; fixed grid -12 to 12 in 0.05 increments",
                   fp_per_gt="false positive pixels divided by true polyp pixels per image",
                   dtype="float32", tf32=False, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                   results=results, counts_sha256=file_sha(args.output / "grid_counts.npz"),
                   paired_sha256=file_sha(args.output / "paired.csv"))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
