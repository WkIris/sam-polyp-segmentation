"""Run the fixed COCO validation routing error on CPU and compare with archived scores."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
EXPORTS = ROOT / "exports"
SUITE = EXPORTS / "opt_suite_20261211"
VALIDATION = EXPORTS / "SAM_E4最后一轮_20261202/validation"
GATE = SUITE / "stage2_domain_moe"
IMAGE, INSTANCE = "457262", "1044963"
sys.path[:0] = [str(ROOT), str(ROOT / "opt_suite_20261211")]


def one(rows, **filters):
    matches = [row for row in rows if all(row[key] == val for key, val in filters.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {filters}, got {len(matches)}")
    return matches[0]


def archived(path, prompt):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return one(csv.DictReader(stream), dataset="COCO", image_id=IMAGE,
                   instance_id=INSTANCE, condition=prompt)


def sample(archive):
    with ZipFile(archive) as z:
        with z.open("manifests/instances_400.csv") as manifest:
            row = one(csv.DictReader(io.TextIOWrapper(manifest, encoding="utf-8-sig", newline="")),
                      image_id=IMAGE, annotation_id=INSTANCE, split="val", category="banana")
        image = z.read(row["image_path"].removeprefix("data/COCO-mini-v1/"))
        mask = z.read(row["mask_path"].removeprefix("data/COCO-mini-v1/"))
    if hashlib.sha256(mask).hexdigest() != row["mask_sha256"]:
        raise ValueError("COCO validation mask does not match the instance manifest")
    with Image.open(io.BytesIO(image)) as im, Image.open(io.BytesIO(mask)) as gt:
        if im.size != gt.size:
            raise ValueError("Image and mask dimensions disagree")
        return np.asarray(im.convert("RGB")), np.asarray(gt.convert("L")) >= 128


def run(args):
    from segment_anything import SamPredictor
    from sam_polyp.evaluate import file_hash, load_for_inference
    from common import dice_iou, interior_point_prompt
    from run_stage2_domain_moe import DomainGateMLP, pool_descriptor

    frozen = json.loads((VALIDATION / "summary.json").read_text(encoding="utf-8"))
    if file_hash(args.loose) != frozen["weights"]["loose"]["checkpoint_sha256"]:
        raise ValueError("Expected the matched E4-Loose epoch 3 weights from 2026-12-02")
    image, truth = sample(args.coco)
    point = interior_point_prompt(truth)
    if point != (217.0, 334.0):
        raise ValueError(f"Unexpected click {point}. Check the COCO mask and SciPy installation.")
    box_row = archived(VALIDATION / "loose.csv", "jitter")
    box = [float(box_row[k]) for k in ("x0", "y0", "x1", "y1")]
    prompts = {
        "jitter": dict(box=np.array(box, dtype=np.float32)),
        "point1": dict(point_coords=np.array([point], dtype=np.float32),
                       point_labels=np.array([1], dtype=np.int32)),
    }
    report = dict(image_id=int(IMAGE), instance_id=int(INSTANCE), split="val",
                  device="cpu", prompt=point, jitter_xyxy=box)
    routed = GATE / "MoE_EmbHard_E4Loose_per_sample.csv"
    gate_ref = float(archived(routed, "jitter")["gate_prob"])
    masks = {}
    torch.set_num_threads(3)
    with torch.inference_mode():
        for label, weights, path in (
            ("E0", None, SUITE / "stage1_wise_ft/E0_per_sample.csv"),
            ("Loose", args.loose, routed),
        ):
            model = load_for_inference(args.base, weights, torch.device("cpu"))
            pred = SamPredictor(model.sam)
            pred.set_image(image)
            if weights is None:
                data = torch.load(GATE / "emb_gate.pt", map_location="cpu", weights_only=True)
                gate = DomainGateMLP(data["in_dim"], data["hidden_dim"]).eval()
                gate.load_state_dict(data["state_dict"])
                desc = pool_descriptor(pred.get_image_embedding()).unsqueeze(0)
                prob = float(torch.sigmoid(gate(desc)).item())
                report.update(gate=prob, gate_archived=gate_ref, chosen="Loose" if prob >= 0.5 else "E0")
                print(f"EmbGate {prob:.9f}, reference {gate_ref:.9f}, chosen {report['chosen']}", flush=True)
            for name, kwargs in prompts.items():
                key = f"{label}_{name}"
                mask = pred.predict(**kwargs, multimask_output=False)[0][0]
                masks[key] = Image.fromarray(mask.astype("uint8") * 255)
                iou = dice_iou(mask, truth)[1]
                ref = float(archived(path, name)["iou"])
                report[key] = dict(iou=iou, archived=ref, difference_pp=(iou - ref) * 100)
                print(f"{key} IoU {iou:.9f}, reference {ref:.9f}, change {(iou-ref)*100:+.6f} pp")
            del model, pred

    report["passed"] = (report["chosen"] == "Loose" and math.isclose(prob, gate_ref, abs_tol=0.0001)
                        and all(abs(report[k]["difference_pp"]) <= 0.015 for k in masks))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, mask in masks.items():
        mask.save(args.out / f"{key}.png")
    (args.out / "case.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(f"Mismatch with archived results. See {args.out / 'case.json'}")
    print(f"PASS: {args.out / 'case.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Official SAM ViT-B checkpoint")
    parser.add_argument("--loose", type=Path, required=True, help="E4-Loose epoch 3 checkpoint")
    parser.add_argument("--coco", type=Path, required=True, help="COCO replay300 + val100 ZIP")
    parser.add_argument("--out", type=Path, required=True, help="Directory for four masks and case.json")
    run(parser.parse_args())
