"""Evaluate a fixed box manifest or predict a mask from a single supplied box."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path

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
    model = build_model(base, record["experiment"], device)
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


@torch.no_grad()
def evaluate_rows(model, prompts, *, device, precision, cache=None, output=None, preview=0):
    model.eval()
    if not prompts:
        raise ValueError("Evaluation requires at least one prompt.")
    rows = []
    previous = None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    for index, prompt in enumerate(prompts):
        sample = prompt.sample
        if sample != previous:
            image, truth = load_sample(sample)
            pixels = np.array(image)
            with autocast(device, precision):
                embedding = cache.get(sample, pixels) if cache is not None else model.encode(pixels)
            previous = sample
        validate_box(prompt.box, image.size)
        with autocast(device, precision):
            logits = model.decode(embedding, truth.shape, prompt.box)
        prediction = (logits > 0).cpu().numpy()
        dice, iou = dice_iou(prediction, truth)
        rows.append(
            dict(
                image_id=sample.image_id,
                instance_id=sample.instance_id,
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
        )
        if output is not None and index < preview:
            save_panel(image, truth, prediction, prompt.box, output / f"sample_{index:02d}.jpg")
    summary = {}
    for condition in dict.fromkeys(row["condition"] for row in rows):
        bucket = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "count": len(bucket),
            "dice": sum(row["dice"] for row in bucket) / len(bucket),
            "iou": sum(row["iou"] for row in bucket) / len(bucket),
        }
    if output is not None:
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            changes = csv.DictWriter(stream, fieldnames=list(rows[0]))
            changes.writeheader()
            changes.writerows(rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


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
    predict = commands.add_parser("predict")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--box", nargs=4, type=float, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for command in (score, predict):
        command.add_argument("--base", type=Path, required=True)
        command.add_argument("--weights", type=Path)
        command.add_argument("--device", default="cuda")
        command.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.command == "prompts":
        make_prompts(args.data_root, args.split, args.output)
        return
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = load_for_inference(args.base, args.weights, device)
    if args.command == "score":
        prompts = read_prompts(args.manifest, args.data_root)
        if args.limit is not None:
            prompts = prompts[:args.limit]
        summary = evaluate_rows(
            model, prompts, device=device, precision=args.precision,
            output=args.output, preview=args.preview,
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
        mask = (model(image, args.box) > 0).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)


if __name__ == "__main__":
    main()
