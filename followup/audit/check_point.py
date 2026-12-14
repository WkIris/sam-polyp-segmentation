"""CPU FP32 comparison of the training click decoder and SamPredictor on one validation instance."""
import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from check import ROOT, EXP, SPLIT, SUITE, digest, ensure, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, help="Unpacked SAM source directory (optional if installed)")
    parser.add_argument("--coco", type=Path, required=True, help="COCO replay300/val100 instance ZIP")
    parser.add_argument("--base", type=Path, default=EXP / "sam_vit_b_01ec64.pth")
    parser.add_argument("--e3", type=Path, default=SPLIT / "outputs/E3/best.pt")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.vendor:
        sys.path.insert(0, str(args.vendor.resolve()))
    from segment_anything import SamPredictor
    from followup.train_replay import point_for, point_logits
    from sam_polyp.evaluate import load_for_inference

    torch.set_num_threads(2)
    ensure(digest(args.e3) == "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990", "E3")
    with ZipFile(args.coco) as z:
        image = z.read("images/val2017/000000429109.jpg")
        mask = z.read("masks/000000429109_169570.png")
    from hashlib import sha256
    ensure(sha256(image).hexdigest() == "1a1a5f1df7d5cf7f3146b333755f402889be7e7dacdd2e0728650f6f99c25ffb", "Image")
    ensure(sha256(mask).hexdigest() == "995ef9c81a24736c995c06919f7a7a3b1ddb5f2c3898d1e6ecb4a3af12ab296e", "Mask")
    with Image.open(io.BytesIO(image)) as im, Image.open(io.BytesIO(mask)) as gt:
        rgb = np.asarray(im.convert("RGB"))
        truth = np.asarray(gt.convert("L")) >= 128
    xy = point_for(truth)
    model = load_for_inference(args.base, args.e3, torch.device("cpu")).eval()
    predictor = SamPredictor(model.sam)
    with torch.inference_mode():
        predictor.set_image(rgb)
        ref = predictor.predict(point_coords=np.array([xy], dtype=np.float32),
                                point_labels=np.array([1], dtype=np.int32),
                                multimask_output=False, return_logits=True)[0][0]
        # Independently exercise the full training path, including preprocessing and encoding.
        actual = point_logits(model, model.encode(rgb), truth.shape, xy).numpy()
    ensure(ref.shape == actual.shape == truth.shape, "Original output shape")
    error = float(np.abs(ref - actual).max())
    disagreement = int(np.count_nonzero((ref > 0) != (actual > 0)))
    pred = actual > 0
    iou = float((pred & truth).sum() / (pred | truth).sum())
    row, = [r for r in rows(SUITE / "stage1_wise_ft/E3_per_sample.csv")
            if r["image_id"] == "429109" and r["instance_id"] == "169570" and r["condition"] == "point1"]
    report = dict(dataset="COCO val", image=429109, annotation=169570, model="E3", device="cpu",
                  precision="fp32", torch=str(torch.__version__), point=xy, shape=list(ref.shape),
                  max_abs_logit_error=error, different_mask_pixels=disagreement, iou=iou,
                  archived_iou=float(row["iou"]))
    ensure(disagreement == 0 and error <= 1e-5, str(report))
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text, encoding="utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
