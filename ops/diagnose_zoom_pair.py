"""Summarize the crop experiment on small prompt footprints in validation."""

import argparse
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from ops.report_trials import error_panel, read_mask, select_cases
from ops.summarize_candidates import read_verified_score
from ops.summarize_trials import SEEDS, read_csv, read_protocol, row_key
from sam_polyp.data import load_sample, overlay, read_prompts


IMAGE_LONG_EDGE = 1024
PATCH_SIZE = 16
SMALL_SIDE_TOKENS = 16
ARMS = ("continued", "crop")
METRICS = ("dice", "boundary_iou")


def short_side_tokens(box, image_size):
    """Project inclusive XYXY spans using SAM's rounded resized dimensions."""
    width, height = image_size
    scale = IMAGE_LONG_EDGE / max(width, height)
    resized_width, resized_height = (int(length * scale + .5) for length in image_size)
    x0, y0, x1, y1 = box
    return min((x1 - x0 + 1) * resized_width / width, (y1 - y0 + 1) * resized_height / height) / PATCH_SIZE


def available_score(root, arm, seed):
    folder = root / "scores" / arm / str(seed)
    return all((folder / name).is_file() for name in ("metrics.csv", "score_verified.json"))


def case_panel(root, data_root, destination, metrics, short_sides):
    cases = select_cases(metrics["continued"], metrics["crop"])
    if not cases:
        return None
    prompts = {(p.sample.image_id, p.sample.instance_id or "", p.condition, *p.box): p
               for p in read_prompts(root / "val_prompts.csv", data_root)}
    margin, cell_width, cell_height, gap, row_height = 24, 316, 224, 12, 280
    width = 2 * margin + 4 * cell_width + 3 * gap
    figure = Image.new("RGB", (width, 88 + len(cases) * row_height), "#f3f5f6")
    draw = ImageDraw.Draw(figure)
    heading, body = ImageFont.load_default(size=26), ImageFont.load_default(size=17)
    draw.text((margin, 18), "Small prompt boxes on held-out validation images", font=heading, fill="#162633")
    draw.text((margin, 53), "Green: overlap     Orange: extra foreground     Blue: missed foreground     Yellow: shared box",
              font=body, fill="#425967")
    recorded = []
    for row_index, (label, key) in enumerate(cases):
        prompt = prompts[key]
        image, truth = load_sample(prompt.sample)
        results = [metrics[arm][key] for arm in ARMS]
        predictions = [read_mask(root / "scores" / arm / "42", result) for arm, result in zip(ARMS, results)]
        panels = [overlay(image, np.zeros_like(truth), prompt.box), overlay(image, truth, prompt.box)]
        panels.extend(error_panel(image, prediction, truth, prompt.box) for prediction in predictions)
        row_top = 87 + row_index * row_height
        draw.text((margin, row_top), f"{label}   |   {key[0]}   |   Short side {short_sides[key[0]]:.1f} patches",
                  font=body, fill="#162633")
        for col, (title, panel) in enumerate(zip(("Image", "Annotation", "Ordinary continuation", "Crop during training"), panels)):
            x, y = margin + col * (cell_width + gap), row_top + 26
            draw.rectangle((x, y, x + cell_width, y + cell_height), fill="#18242c")
            panel.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            figure.paste(panel, (x + (cell_width - panel.width) // 2, y + (cell_height - panel.height) // 2))
            draw.text((x, y + cell_height + 5), title, font=body, fill="#162633")
        recorded.append({"label": label, "image_id": key[0], "condition": key[2],
                         **{arm: {metric: float(result[metric]) for metric in METRICS}
                            for arm, result in zip(ARMS, results)}})
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.save(destination, quality=94, subsampling=0)
    return {"file": destination.name, "seed": 42, "cases": recorded}


def diagnose_zoom_pair(run_root, *, data_root=None, panel=None):
    root = Path(run_root)
    val_prompts, val_groups = (root / name for name in ("val_prompts.csv", "val_groups.csv"))
    protocol = read_protocol(val_prompts, val_groups)
    sizes = {row["image_id"]: (int(row["width"]), int(row["height"]))
             for row in read_csv(val_groups) if row["split"] == "val"}
    short_sides = {key[0]: short_side_tokens(key[3:], sizes[key[0]])
                   for index in protocol.exact for key in (protocol.keys[index],)}
    selected = [i for i in protocol.rough if short_sides[protocol.keys[i][0]] < SMALL_SIDE_TOKENS]
    if not selected:
        raise ValueError("The fixed validation subgroup is empty.")
    keys = [protocol.keys[i] for i in selected]
    result = {
        "subgroup": {
            "count": len(selected), "image_count": len(protocol.rough), "threshold_tokens": SMALL_SIDE_TOKENS,
            "description": "Exact box short side <16 patches after SAM's 1024-long-edge resize with 16-pixel patches.",
            "image_ids": [key[0] for key in keys],
        },
        "seeds": {}, "missing_seeds": [], "receipts": {},
    }
    seed42_rows = {}
    for seed in SEEDS:
        if not all(available_score(root, arm, seed) for arm in ARMS):
            result["missing_seeds"].append(seed)
            continue
        paired, receipts = {}, {}
        for arm in ARMS:
            scores, proof = read_verified_score(root, "scores", arm, seed, protocol)
            path = root / proof["metrics"]
            rows = {row_key(row): row for row in read_csv(path)}
            for key in keys:
                row = rows[key]
                if not row.get("mask_sha256"):
                    raise ValueError(f"Missing mask hash for {arm}:{seed} validation image {key[0]}.")
                prediction = read_mask(path.parent, row)
                if prediction.shape[::-1] != sizes[key[0]]:
                    raise ValueError(f"Prediction mask is not at original image size for {key[0]}.")
            paired[arm] = {"count": len(selected), **{metric: float(scores[metric][selected].mean()) for metric in METRICS}}
            receipts[arm] = {**proof, "subgroup_masks_verified": len(keys)}
            if seed == 42:
                seed42_rows[arm] = {key: rows[key] for key in keys}
        paired["changes_pp"] = {metric: 100 * (paired["crop"][metric] - paired["continued"][metric])
                                for metric in METRICS}
        result["seeds"][str(seed)] = paired
        result["receipts"][str(seed)] = receipts
    result["mean_changes_pp"] = {metric: mean(seed["changes_pp"][metric] for seed in result["seeds"].values())
                                 for metric in METRICS} if result["seeds"] else None
    if panel is not None and seed42_rows:
        panel_proof = case_panel(root, Path(data_root), Path(panel), seed42_rows, short_sides)
        if panel_proof is not None:
            result["panel"] = panel_proof
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    if args.panel is not None and args.data_root is None:
        parser.error("--panel requires --data-root with the staged train/validation data.")
    result = diagnose_zoom_pair(args.run_root, data_root=args.data_root, panel=args.panel)
    text = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
