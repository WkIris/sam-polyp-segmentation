"""Run the official E4 checkpoint on two fixed validation examples (CPU, FP32)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from sam_polyp.data import Prompt, Sample
from sam_polyp.evaluate import evaluate_rows, file_hash, load_for_inference

# Pinned receipts: exports/SAM_E4最后一轮_20261202/validation/summary.json
BASE_HASH = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
E4_HASH = "1a1fbebfcb585880e7106e7206d015f33656a74ae56edfed0eadbf77a321146c"
K_PROMPTS = "fd9b9d84021fd6466dbf622e13a027973de185997bc5da9639bbaf8d2e49e9ac"
C_PROMPTS = "26437540d82dcb5c071785fc4f4f80a1c5d84c83a835004636b4724fdb7a3e2e"
COCO_IMAGE = "1a1a5f1df7d5cf7f3146b333755f402889be7e7dacdd2e0728650f6f99c25ffb"
K_ID = "cju0t4oil7vzk099370nun5h9"
# Reference jitter rows: exports/SAM_E4最后一轮_20261202/validation/sealed_e4.csv
REFERENCE = {
    "Kvasir": dict(dice=0.9723984437979741, iou=0.9462796527789621),
    "COCO": dict(dice=0.9076915486703834, iou=0.8309846431797652),
}
TOLERANCE_PP = 0.015


def verified(archive, member, expected):
    raw = archive.read(member)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {archive.filename} / {member}")
    return raw


def prepare(args, tmp):
    # Read only the fixed members. Never extract arbitrary archive paths or test images.
    weights = tmp / "E4_replay_epoch3.pt"
    with ZipFile(args.handoff) as b, ZipFile(args.kvasir) as k:
        weights.write_bytes(verified(b, "weights/E4_replay_epoch3.pt", E4_HASH))
        manifest = json.loads(verified(b, "prompts/val_boxes_v1.json", K_PROMPTS))
        for archive, split in ((b, "splits/val.txt"), (k, "sam_polyp/splits/val.txt")):
            names = verified(archive, split, manifest["split_sha256"]).decode("utf-8-sig").splitlines()
            if len(names) != 150 or names[0] != K_ID + ".jpg":
                raise ValueError("Unexpected Kvasir validation split")
        row = manifest["samples"][0]
        if manifest["split"] != "val" or row["filename"] != names[0]:
            raise ValueError("Unexpected Kvasir validation prompt")
        polyp = Sample(K_ID, None, tmp / "polyp.jpg", tmp / "polyp_mask.jpg")
        for field, path in (("image", polyp.image_path), ("mask", polyp.mask_path)):
            member = f"sam_polyp/data/Kvasir-SEG/{field}s/{K_ID}.jpg"
            path.write_bytes(verified(k, member, row[field + "_sha256"]))
        k_prompt = Prompt(polyp, "jitter", tuple(row["boxes"]["jitter"]))

    with ZipFile(args.coco) as c:
        val = json.loads(verified(c, "manifests/val.json", C_PROMPTS))["samples"]
        row, = (r for r in val if r["image_id"] == 429109 and r["annotation_id"] == 169570)
        if len(val) != 100 or row["source_split"] != "val2017" or row["category"] != "train":
            raise ValueError("Unexpected COCO validation instance")
        train = Sample("429109", "169570", tmp / "train.jpg", tmp / "train_mask.png")
        train.image_path.write_bytes(verified(c, "images/val2017/000000429109.jpg", COCO_IMAGE))
        train.mask_path.write_bytes(verified(c, "masks/000000429109_169570.png", row["mask_sha256"]))
        c_prompt = Prompt(train, "jitter", tuple(row["boxes"]["jitter"]))
    return weights, {"Kvasir": k_prompt, "COCO": c_prompt}


def run(args):
    if file_hash(args.base) != BASE_HASH:
        raise ValueError("Expected the original SAM ViT-B sam_vit_b_01ec64.pth")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.out}")
    torch.set_num_threads(3)
    device = torch.device("cpu")
    report = dict(split="val", checkpoint_sha256=E4_HASH, device="cpu", precision="fp32",
                  tolerance_pp=TOLERANCE_PP, examples={}, passed=True)
    with TemporaryDirectory(dir=args.out) as folder:
        weights, prompts = prepare(args, Path(folder))
        model = load_for_inference(args.base, weights, device)
        for dataset, prompt in prompts.items():
            values = evaluate_rows(model, [prompt], device=device, precision="fp32",
                                   output=args.out / dataset, save_masks=True)["jitter"]
            ref = REFERENCE[dataset]
            diff = {metric: (values[metric] - ref[metric]) * 100 for metric in ref}
            report["examples"][dataset] = dict(image_id=prompt.sample.image_id,
                instance_id=prompt.sample.instance_id, box=prompt.box, measured=values,
                archived=ref, difference_pp=diff)
            report["passed"] &= all(abs(x) <= TOLERANCE_PP for x in diff.values())
            print(f"{dataset}: Dice {values['dice']:.9f} ({diff['dice']:+.6f} pp), "
                  f"IoU {values['iou']:.9f} ({diff['iou']:+.6f} pp)", flush=True)
    path = args.out / "e4_check.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(f"Difference exceeds {TOLERANCE_PP} percentage points. See {path}")
    print(f"PASS: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Official SAM ViT-B .pth")
    parser.add_argument("--kvasir", type=Path, required=True, help="Kvasir-SEG fixed split ZIP")
    parser.add_argument("--coco", type=Path, required=True, help="COCO replay300 + val100 ZIP")
    parser.add_argument("--handoff", type=Path, required=True, help="B's E4 replay checkpoint ZIP")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    run(parser.parse_args())
