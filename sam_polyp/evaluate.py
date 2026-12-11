"""Evaluate a fixed box manifest or predict a mask from a single supplied box."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from sam_polyp.data import dice_iou, load_sample, make_prompts, overlay, read_prompts, validate_box
from sam_polyp.model import build_model


SAM_REVISION = "6fdee8f2727f4506cfbbe553e23b895e27956588"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 needs a CUDA device with BF16 support. Use --precision fp32.")
    return torch.autocast("cuda", dtype=torch.bfloat16)


def load_for_inference(base, weights, device):
    if weights is None:
        return build_model(base, "E0", device).eval()
    record = torch.load(weights, map_location="cpu", weights_only=True)
    if record["sam_revision"] != SAM_REVISION or record["base_sha256"] != file_hash(base):
        raise ValueError("The SAM revision or base checkpoint hash does not match the fine-tuned weights.")
    model = build_model(base, record["experiment"], device, variant=record.get("variant", "standard"))
    model.load_delta_state_dict(record["delta"])
    return model.eval()


def save_panel(image, truth, prediction, box, path):
    panels = [image, overlay(image, truth, box), overlay(image, prediction, box)]
    width, height = image.size
    panel = Image.new("RGB", (width * len(panels), height))
    for index, part in enumerate(panels):
        panel.paste(part, (index * width, 0))
    panel.thumbnail((1800, 800), Image.Resampling.LANCZOS)
    panel.save(path)


def _erode_rows(mask: np.ndarray, radius: int) -> np.ndarray:
    window = 2 * radius + 1
    height, width = mask.shape
    eroded = np.zeros_like(mask)
    if width >= window:
        # A full foreground window survives erosion. Pixels within radius of
        # an image edge never survive, since pixels outside the image are zero.
        prefix = np.empty((height, width + 1), dtype=np.int32)
        prefix[:, 0] = 0
        np.cumsum(mask, axis=1, dtype=prefix.dtype, out=prefix[:, 1:])
        eroded[:, radius:-radius] = prefix[:, window:] - prefix[:, :-window] == window
    return eroded


def boundary_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Cheng et al. Boundary IoU with the original 2% image-diagonal band."""
    if pred.shape != truth.shape or truth.ndim != 2:
        raise ValueError(f"Expected two masks at the same original size: {pred.shape}, {truth.shape}")
    radius = max(1, round(0.02 * math.hypot(*truth.shape)))

    def inner_boundary(mask):
        mask = mask.astype(bool, copy=False)
        eroded = _erode_rows(_erode_rows(mask, radius).T, radius).T
        return mask & ~eroded

    return dice_iou(inner_boundary(pred), inner_boundary(truth))[1]


def _score_prediction(index, prompt, image, truth, logits, *, output, preview, with_boundary_iou, save_masks):
    prediction = (logits > 0).cpu().numpy()
    dice, iou = dice_iou(prediction, truth)
    row = dict(
        image_id=prompt.sample.image_id,
        instance_id=prompt.sample.instance_id,
        condition=prompt.condition,
        x0=prompt.box[0],
        y0=prompt.box[1],
        x1=prompt.box[2],
        y1=prompt.box[3],
        dice=dice,
        iou=iou,
        foreground_fraction=float(truth.mean()),
        mask_sha256=hashlib.sha256(prediction.tobytes()).hexdigest(),
    )
    if with_boundary_iou:
        row["boundary_iou"] = boundary_iou(prediction, truth)
    if save_masks:
        relative_path = f"masks/mask_{index:04d}.png"
        Image.fromarray(prediction.astype(np.uint8) * 255).save(output / relative_path)
        row.update(
            mask_path=relative_path,
            fp_pixels=int(np.count_nonzero(prediction & ~truth)),
            fn_pixels=int(np.count_nonzero(~prediction & truth)),
        )
    if output is not None and index < preview:
        save_panel(image, truth, prediction, prompt.box, output / f"sample_{index:02d}.jpg")
    return row


def _write_scores(rows, output, with_boundary_iou):
    summary = {}
    for condition in dict.fromkeys(row["condition"] for row in rows):
        bucket = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "count": len(bucket),
            "dice": sum(row["dice"] for row in bucket) / len(bucket),
            "iou": sum(row["iou"] for row in bucket) / len(bucket),
        }
        if with_boundary_iou:
            summary[condition]["boundary_iou"] = sum(row["boundary_iou"] for row in bucket) / len(bucket)
    if output is not None:
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            changes = csv.DictWriter(stream, fieldnames=list(rows[0]))
            changes.writeheader()
            changes.writerows(rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _synchronized_clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


@torch.no_grad()
def evaluate_rows(
    model, prompts, *, device, precision, cache=None, output=None, preview=0, with_boundary_iou=False,
    save_masks=False, mask_passes=1, compare_passes=False,
):
    if not prompts:
        raise ValueError("Evaluation requires at least one prompt.")
    if mask_passes not in (1, 2):
        raise ValueError("mask_passes must be 1 or 2.")
    if compare_passes and (mask_passes != 2 or output is None or cache is not None):
        raise ValueError("Comparing passes requires two passes, an output directory, and uncached encoding.")
    if save_masks and output is None:
        raise ValueError("Saving masks requires an output directory.")
    model.eval()
    folders = {"pass1": output / "pass1", "pass2": output / "pass2"} if compare_passes else {"final": output}
    for folder in folders.values():
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
        if save_masks:
            (folder / "masks").mkdir(exist_ok=True)

    indexed = enumerate(prompts)
    if compare_passes:
        # Group even interleaved prompts so each image is encoded exactly once.
        by_image = {}
        for index, prompt in indexed:
            by_image.setdefault(prompt.sample.image_path, []).append((index, prompt))
        indexed = chain.from_iterable(by_image.values())

    rows_by_pass = {name: {} for name in folders}
    encode_times, decode_times = [], {}
    previous = None
    for index, prompt in indexed:
        sample = prompt.sample
        if sample != previous:
            image, truth = load_sample(sample)
            if not compare_passes or previous is None or sample.image_path != previous.image_path:
                pixels = np.array(image)
                with autocast(device, precision):
                    if compare_passes:
                        start = _synchronized_clock(device)
                        embedding = model.encode(pixels)
                        elapsed = 1000 * (_synchronized_clock(device) - start)
                        encode_times.append({"image_id": sample.image_id, "encode_ms": elapsed})
                    else:
                        embedding = cache.get(sample, pixels) if cache is not None else model.encode(pixels)
            previous = sample
        validate_box(prompt.box, image.size)
        with autocast(device, precision):
            if compare_passes:
                start = _synchronized_clock(device)
                pass_ends = {}

                def finish_pass(pass_number):
                    pass_ends[pass_number] = _synchronized_clock(device)

                logits_list = model.decode_passes(
                    embedding, truth.shape, prompt.box, passes=2, on_pass_complete=finish_pass,
                )
                decode_times[index] = {
                    "image_id": sample.image_id, "instance_id": sample.instance_id, "condition": prompt.condition,
                    "pass1_ms": 1000 * (pass_ends[1] - start),
                    "refine_increment_ms": 1000 * (pass_ends[2] - pass_ends[1]),
                }
            elif mask_passes == 2:
                logits_list = model.decode_passes(embedding, truth.shape, prompt.box, passes=2)[-1:]
            else:
                logits_list = (model.decode(embedding, truth.shape, prompt.box),)
        for (name, folder), logits in zip(folders.items(), logits_list, strict=True):
            rows_by_pass[name][index] = _score_prediction(
                index, prompt, image, truth, logits, output=folder, preview=preview,
                with_boundary_iou=with_boundary_iou, save_masks=save_masks,
            )

    summaries = {
        name: _write_scores([row for _, row in sorted(rows_by_pass[name].items())], folder, with_boundary_iou)
        for name, folder in folders.items()
    }
    if not compare_passes:
        return summaries["final"]
    decodes = [row for _, row in sorted(decode_times.items())]
    timing = {
        "device": str(device),
        "precision": precision,
        "cuda_synchronized": device.type == "cuda",
        "encode": encode_times,
        "decode": decodes,
        "mean_ms": {
            "encode_per_image": float(np.mean([entry["encode_ms"] for entry in encode_times])),
            "pass1_per_prompt": float(np.mean([entry["pass1_ms"] for entry in decodes])),
            "refine_increment_per_prompt": float(np.mean([entry["refine_increment_ms"] for entry in decodes])),
        },
    }
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prompts")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--split", choices=("train", "val", "test"), required=True)
    prepare.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--data-root", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--preview", type=int, default=0)
    score.add_argument("--limit", type=int)
    score.add_argument("--boundary-iou", action="store_true", help="Also report boundary overlap at original size.")
    score.add_argument("--save-masks", action="store_true", help="Save prediction PNGs and error counts per row.")
    score.add_argument("--compare-passes", action="store_true", help="Score and time both passes of two-pass inference.")
    predict = commands.add_parser("predict")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--box", nargs=4, type=float, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for command in (score, predict):
        command.add_argument("--base", type=Path, required=True)
        command.add_argument("--weights", type=Path)
        command.add_argument("--device", default="cuda")
        command.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
        command.add_argument("--mask-passes", choices=(1, 2), type=int, default=1)
    args = parser.parse_args()
    if args.command == "prompts":
        make_prompts(args.data_root, args.split, args.output)
        return
    if args.command == "score" and args.compare_passes and args.mask_passes != 2:
        score.error("--compare-passes requires --mask-passes 2.")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = load_for_inference(args.base, args.weights, device)
    if args.command == "score":
        prompts = read_prompts(args.manifest, args.data_root)
        if args.limit is not None:
            prompts = prompts[:args.limit]
        summary = evaluate_rows(
            model, prompts, device=device, precision=args.precision,
            output=args.output, preview=args.preview, with_boundary_iou=args.boundary_iou, save_masks=args.save_masks,
            mask_passes=args.mask_passes, compare_passes=args.compare_passes,
        )
        print(json.dumps(summary))
        return
    with Image.open(args.image) as source:
        image = np.array(source.convert("RGB"))
    height, width = image.shape[:2]
    try:
        validate_box(args.box, (width, height))
    except ValueError as error:
        parser.error(str(error))
    with torch.no_grad(), autocast(device, args.precision):
        if args.mask_passes == 2:
            embedding = model.encode(image)
            logits = model.decode_passes(embedding, (height, width), args.box, passes=2)[-1]
        else:
            logits = model(image, args.box)
        mask = (logits > 0).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)


if __name__ == "__main__":
    main()
