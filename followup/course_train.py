"""Course extension of train_replay.py. Paired prompts on COCO, no test evaluation."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "opt_suite_20261211"), str(ROOT / "ops")]
import common
from e4_loose_prompts import replay_training_box
from run_stage3_distill import distillation_loss
from sam_polyp.train import segmentation_loss, save_checkpoint, frozen_fingerprint
from sam_polyp.evaluate import load_for_inference, SAM_REVISION, file_hash

BASE_SHA = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
ARMS = ("normal", "boxes", "mixed", "joint")


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def point_for(truth):
    if truth.ndim != 2 or not truth.any():
        raise ValueError("Need a nonempty binary mask")
    y, x = np.unravel_index(np.argmax(distance_transform_edt(truth)), truth.shape)
    return (float(x), float(y))


def point_logits(model, embedding, shape, xy):
    # Same half-pixel convention as SamPredictor.predict. Only the decoder and LoRA receive gradients.
    sam = model.sam
    pt = model.resize.apply_coords(np.asarray([xy], dtype=np.float32), shape)
    coords = torch.as_tensor(pt, dtype=torch.float32, device=sam.device)[None, :, :]
    labels = torch.ones((1, 1), device=sam.device, dtype=torch.int32)
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        pe = sam.prompt_encoder.get_dense_pe()
    low, _ = sam.mask_decoder(image_embeddings=embedding, image_pe=pe,
                              sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                              multimask_output=False)
    input_shape = model.resize.get_preprocess_shape(*shape, model.resize.target_length)
    return sam.postprocess_masks(low.float(), input_shape, shape)[0, 0]


def point_ids(replay, seed, epoch):
    # Every COCO training instance receives both types over 3 epochs. Keep total steps fixed.
    ids = sorted(str(r["image_id"]) for r in replay)
    if len(set(ids)) != len(ids) or len(ids) % 2:
        raise ValueError("Expected an even number of distinct COCO images")
    random.Random(f"points-v1:{seed}").shuffle(ids)
    return set(ids[(epoch - 1) % 2::2])


def schedule(samples, replay, arm, seed, epoch, make_boxes, root):
    use_pts = point_ids(replay, seed, epoch) if arm == "mixed" else set()
    for r in samples:
        image, truth = common.load_pixels(root, r)
        key = f"train:{seed}:{epoch}:{r['domain']}:{r['image_id']}:{r['instance_id']}"
        boxes = make_boxes(truth, key)
        box = replay_training_box(r["domain"].lower(), boxes["jitter"], boxes["exact"], image.size,
                                  seed=seed, epoch=epoch, image_id=r["image_id"])
        if arm == "normal":
            box = boxes["jitter"]
        point = r["domain"] == "COCO" and (arm == "joint" or str(r["image_id"]) in use_pts)
        yield r, np.asarray(image), truth, box, point_for(truth) if point else None


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=ROOT / ".sam-work/e4_final_round_20261202/project")
    p.add_argument("--base", type=Path, default=ROOT / "exports/sam_vit_b_01ec64.pth")
    p.add_argument("--vendor", type=Path, default=ROOT / ".work/upstream-sam-6fdee8f")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="4 train and 4 val examples only")
    return p.parse_args()


def main():
    a = parse()
    root, out = a.project.resolve(), a.out.resolve()
    sys.path[:0] = [str(a.vendor.resolve()), str(root / "baseline")]
    from segment_anything import SamPredictor
    from evaluate_sam import make_boxes
    import train_matched

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 is required")
    if a.resume and not (out / "resume.pt").is_file():
        raise ValueError("Cannot resume without resume.pt")
    if not a.resume and out.exists() and any(out.iterdir()):
        raise ValueError("Select a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    if file_hash(a.base) != BASE_SHA:
        raise ValueError("Unexpected base weights")
    common.PROJECT_ROOT = root
    common.setup_paths = lambda: None  # imports use only the selected project + pinned vendor
    common.setup_determinism()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    polyp, replay, suites = train_matched.load_inputs(root)
    if a.smoke:
        suites = [(name, rows[:2], manifest) for name, rows, manifest in suites]
    e3 = root / "handoffs/20261129_A/outputs/E3/best.pt"
    device = torch.device("cuda")
    config = dict(arm=a.arm, seed=a.seed, smoke=a.smoke, epochs=1 if a.smoke else 3,
                  initial=file_hash(e3), base_sha256=BASE_SHA, sam_revision=SAM_REVISION,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  steps=4 if a.smoke else 1000, train_precision="bf16", val_precision="fp32",
                  selection="fixed last epoch", lr=1e-5, weight_decay=0.01,
                  input_hash=file_hash(root / "baseline/retention_inputs_v1.json"),
                  script=file_hash(Path(__file__)), distill_code=file_hash(ROOT / "opt_suite_20261211/run_stage3_distill.py"),
                  model_code=file_hash(ROOT / "sam_polyp/model.py"), trainer=file_hash(Path(train_matched.__file__)))
    config["co_prompt"] = a.arm == "joint"
    student = load_for_inference(a.base, e3, device)
    student.activation_checkpointing = True
    params = [p for p in student.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 4205796:
        raise RuntimeError("Unexpected trainable parameter count")
    opt = torch.optim.AdamW(params, lr=config["lr"], weight_decay=config["weight_decay"])
    frozen = frozen_fingerprint(student)
    start_ep, start_step, history, acc = 1, 0, [], []
    carry = 0.0
    if a.resume:
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Run configuration changed")
        start_ep, start_step, history, acc = state["epoch"], state["step"], state["history"], state["acc"]
        carry = state["train_seconds"]
        student.load_delta_state_dict(state["delta"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    write(out / "config.json", config)
    print(f"BEGIN {a.arm} {config['gpu']} resume={a.resume} epoch={start_ep} step={start_step}", flush=True)
    for ep in range(start_ep, config["epochs"] + 1):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        student.train()
        before = student.delta_state_dict()
        records = train_matched.epoch_samples(polyp, replay, "replay", a.seed, ep, smoke=a.smoke)
        if a.smoke and a.arm == "mixed":
            pts = point_ids(replay, a.seed, ep)
            records = [r for r in records if r["domain"] == "Kvasir"] + [
                next(r for r in replay if (str(r["image_id"]) in pts) == flag) for flag in (False, True)]
        if len(records) != config["steps"]:
            raise ValueError("Unexpected training length")
        todo = schedule(records[start_step:], replay, a.arm, a.seed, ep, make_boxes, root)
        for step, (r, rgb, truth, box, pt) in enumerate(todo, start_step + 1):
            opt.zero_grad(set_to_none=True)
            both = pt is not None and a.arm == "joint"
            box_loss = click_loss = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = student.encode(rgb)
                pred = (student.decode(feat, rgb.shape[:2], box) if pt is None else
                        point_logits(student, feat, rgb.shape[:2], pt))
                loss = segmentation_loss(pred, truth)
                if both:
                    # No concatenated prompt: each prediction receives only its own cue.
                    box_pred = student.decode(feat, rgb.shape[:2], box)
                    box_term = segmentation_loss(box_pred, truth)
                    click_loss, box_loss = float(loss.detach()), float(box_term.detach())
                    loss = 0.5 * (loss + box_term)
                    del box_pred, box_term
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss epoch {ep} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=float("inf"), error_if_nonfinite=True)
            opt.step()
            acc.append(dict(step=step, domain=r["domain"], image_id=str(r["image_id"]),
                            instance_id=str(r["instance_id"]), kind="both" if both else ("point" if pt else "box"),
                            xy=json.dumps(pt or box), loss=float(loss.detach()),
                            paired_box=json.dumps(box) if both else "", box_loss=box_loss, point_loss=click_loss))
            del loss, pred, feat
            if step == 1 or step % 25 == 0 or step == len(records):
                elapsed = time.perf_counter() - t0 + carry
                print(f"{a.arm} ep {ep} step {step}/{len(records)} elapsed {elapsed:.1f}s "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
                write(out / "progress.json", dict(epoch=ep, step=step, train_seconds=elapsed, arm=a.arm))
            if step % 100 == 0 or step == len(records):
                save_checkpoint(out / "resume.pt", dict(config=config, epoch=ep, step=step, history=history,
                    acc=acc, delta=student.delta_state_dict(), optimizer=opt.state_dict(), train_seconds=elapsed,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
        elapsed = time.perf_counter() - t0 + carry
        peak = torch.cuda.max_memory_allocated() / 2**30
        counts = Counter(r["domain"] + "_" + r["kind"] for r in acc)
        npts = 150 if a.arm == "mixed" else 0
        njoint = 300 if a.arm == "joint" else 0
        if not a.smoke and counts != Counter(Kvasir_box=700, COCO_box=300-npts-njoint,
                                              COCO_point=npts, COCO_both=njoint):
            raise ValueError(f"Invalid prompt allocation {counts}")
        if frozen_fingerprint(student) != frozen:
            raise RuntimeError("Frozen parameters changed")
        delta = student.delta_state_dict()
        changed = [name for name in before if not torch.equal(before[name], delta[name])]
        if len(records) > start_step and not all(any(x in n for n in changed) for x in ("mask_decoder", "image_encoder")):
            raise RuntimeError("No update in decoder or LoRA")
        state = dict(experiment="E3", variant="standard", run_label=a.arm, sam_revision=SAM_REVISION,
                     base_sha256=BASE_SHA, epoch=ep, delta=delta, config=config)
        save_checkpoint(out / f"epoch_{ep}.pt", state)
        common.write_csv(out / f"train_{ep}.csv", acc)
        student.eval()
        metrics, rows = common.evaluate_predictor_on_val(SamPredictor(student.sam), suites,
                                                         f"{a.arm}_ep{ep}")
        if len(rows) != (16 if a.smoke else 1050):
            raise ValueError("Unexpected validation count")
        common.write_csv(out / f"val_epoch_{ep}_per_sample.csv", rows)
        history.append(dict(epoch=ep, train_seconds=elapsed, peak_gib=peak, samples=dict(counts),
                            metrics=metrics, frozen_ok=True, weight_hash=file_hash(out / f"epoch_{ep}.pt")))
        write(out / "history.json", history)
        print(f"END {a.arm} epoch {ep} K Dice={metrics['Kvasir/jitter']['dice_pct']:.4f} "
              f"COCO point IoU={metrics['COCO/point1']['iou_pct']:.4f}", flush=True)
        acc, start_step, carry = [], 0, 0.0
    write(out / "completed.json", dict(smoke=a.smoke, arm=a.arm, epochs=len(history), final=history[-1]))


if __name__ == "__main__":
    main()
