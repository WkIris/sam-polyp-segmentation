"""Train and validate SAM on the team's fixed train/validation split."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import avg_pool2d, binary_cross_entropy_with_logits, interpolate

from sam_polyp.data import (
    CROP_CONTEXT_FRACTION, CROP_FALLBACK_FRACTION, CROP_MAX_FRACTION, CROP_MIN_FRACTION,
    CROP_PROBABILITY, CROP_VERSION,
    LOOSE_BOX_MAX_FRACTION, LOOSE_BOX_MIN_FRACTION, LOOSE_BOX_PROBABILITY, LOOSE_BOX_VERSION,
    jitter_box, load_sample, read_prompts, read_split, tight_box, training_crop, training_loose_box,
)
from sam_polyp.evaluate import SAM_REVISION, autocast, evaluate_rows, file_hash
from sam_polyp.model import build_model
from sam_polyp.schedule import better_checkpoint, epoch_order
from sam_polyp.trial_methods import LowFillLossWeights, TrialAugmentation, cosine_learning_rate, trial_bce


BOUNDARY_LONG_EDGE = 352
BOUNDARY_KERNEL = 31
BOUNDARY_STRENGTH = 5
DEFAULT_LEARNING_RATE = 1e-4
COSINE_MIN_LEARNING_RATE = 1e-5
TRIAL_LOSSES = ("hard_background", "uncertain_points")
TRIAL_MODELS = ("neck_norm", "hq_fusion")
PAIRED_INTERVENTIONS = {"paired_boxes": 0.0, "paired_background": 0.25}
TRAINING_INTERVENTIONS = (*PAIRED_INTERVENTIONS, "train_crop")
TRIALS = ("color_exchange", *TRIAL_LOSSES, *TRIAL_MODELS, "cosine", "low_fill_weight", "loose_boxes",
          *TRAINING_INTERVENTIONS)


@dataclass(frozen=True)
class TrialSettings:
    color_exchange: bool
    loss: str | None
    model_variant: str
    cosine: bool
    low_fill_weight: bool
    loose_boxes: bool
    training_intervention: str | None


def trial_settings(trials):
    losses = [trial for trial in trials if trial in TRIAL_LOSSES]
    models = [trial for trial in trials if trial in TRIAL_MODELS]
    interventions = [trial for trial in trials if trial in TRAINING_INTERVENTIONS]
    if len(set(trials)) != len(trials) or len(losses) > 1 or len(models) > 1:
        raise ValueError("Each trial intervention category may be set only once.")
    if interventions and (len(interventions) != 1 or set(trials) - {interventions[0], "neck_norm"}):
        raise ValueError("Paired box and crop trials may each be combined only with neck_norm.")
    return TrialSettings("color_exchange" in trials, next(iter(losses), None),
                         next(iter(models), "standard"), "cosine" in trials,
                         "low_fill_weight" in trials, "loose_boxes" in trials, next(iter(interventions), None))


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_initial_weights(path, model, *, base_hash, seed):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("sam_revision") != SAM_REVISION or record.get("base_sha256") != base_hash:
        raise ValueError("Initial checkpoint must use the same SAM revision and original weights.")
    if record.get("experiment") != model.experiment or record.get("variant", "standard") != model.variant:
        raise ValueError("Initial checkpoint must use the same experiment and model variant.")
    if record.get("config", {}).get("seed") != seed:
        raise ValueError("Initial checkpoint must use the same training seed.")
    model.load_delta_state_dict(record["delta"])


def _boundary_weights(target):
    scale = BOUNDARY_LONG_EDGE / max(target.shape)
    resized_shape = tuple(max(1, round(length * scale)) for length in target.shape)
    resized = interpolate(target[None, None], size=resized_shape, mode="area")
    local_mean = avg_pool2d(
        resized, kernel_size=BOUNDARY_KERNEL, stride=1,
        padding=BOUNDARY_KERNEL // 2, count_include_pad=False,
    )
    restored_mean = interpolate(
        local_mean, size=target.shape, mode="bilinear", align_corners=False,
    )[0, 0]
    return 1 + BOUNDARY_STRENGTH * (restored_mean - target).abs()


def segmentation_loss(logits, truth, *, loss="dice_bce", box=None, seed=42, epoch=0, image_id=""):
    logits = logits.float()
    target = torch.as_tensor(truth, device=logits.device, dtype=torch.float32)
    probability = logits.sigmoid()
    dice_loss = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    if loss == "boundary_bce":
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights = _boundary_weights(target)
            per_pixel = binary_cross_entropy_with_logits(logits, target, reduction="none")
            weighted_bce = (weights * per_pixel).sum() / weights.sum()
        return weighted_bce + dice_loss
    if loss in TRIAL_LOSSES:
        return dice_loss + trial_bce(logits, target, box, loss, seed=seed, epoch=epoch, image_id=image_id)
    return binary_cross_entropy_with_logits(logits, target) + dice_loss


class EmbeddingCache:
    def __init__(self, base_hash, precision, directory, model, device):
        self.directory = directory / f"{SAM_REVISION}-{base_hash}-{precision}-rgb1024"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.device = device

    @torch.no_grad()
    def get(self, sample, image):
        path = self.directory / (file_hash(sample.image_path) + ".pt")
        if not path.is_file():
            embedding = self.model.encode(image)
            save_checkpoint(path, embedding.detach().cpu())
            return embedding
        return torch.load(path, map_location="cpu", weights_only=True).to(self.device)


def frozen_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def training_box(experiment, sample, truth, seed, epoch, *, loose_boxes=False):
    exact = tight_box(truth)
    if experiment == "E1":
        return exact
    if loose_boxes:
        height, width = truth.shape
        widened = training_loose_box(exact, (width, height), seed=seed, epoch=epoch, image_id=sample.image_id)
        if widened is not None:
            return widened
    return jitter_box(truth, exact, seed=seed, key=f"train:{epoch}:{sample.image_id}")


def sample_loss(model, cache, sample, image, truth, box, *, mask_passes=1, loss="dice_bce", seed=42, epoch=0):
    if mask_passes == 1:
        if cache is None:
            logits = model(image, box)
        else:
            logits = model.decode(cache.get(sample, image), truth.shape, box)
        return segmentation_loss(logits, truth, loss=loss, box=box, seed=seed, epoch=epoch,
                                 image_id=sample.image_id)

    embedding = model.encode(image) if cache is None else cache.get(sample, image)
    first, second = model.decode_passes(embedding, truth.shape, box, passes=2)
    return 0.5 * (segmentation_loss(first, truth) + segmentation_loss(second, truth))


def box_background_consistency(exact_logits, wide_logits, truth, wide_box):
    """Penalize new foreground probability on true background inside the widened box."""
    left, top, right, bottom = wide_box
    region = np.s_[top:bottom + 1, left:right + 1]
    exact_probability = exact_logits[region].detach().float().sigmoid()
    wide_probability = wide_logits[region].float().sigmoid()
    background = ~torch.as_tensor(truth[region], device=wide_logits.device, dtype=torch.bool)
    increase_squared = (wide_probability - exact_probability).clamp_min(0).square()
    return (increase_squared * background).sum() / background.sum().clamp_min(1)


def paired_box_loss(model, image, truth, exact_box, wide_box, *, consistency_weight):
    embedding = model.encode(image)
    exact_logits = model.decode(embedding, truth.shape, exact_box)
    wide_logits = model.decode(embedding, truth.shape, wide_box)
    loss = 0.5 * (segmentation_loss(exact_logits, truth) + segmentation_loss(wide_logits, truth))
    if consistency_weight:
        loss = loss + consistency_weight * box_background_consistency(exact_logits, wide_logits, truth, wide_box)
    return loss


@torch.no_grad()
def subset_loss(model, cache, samples, device, precision, loss, *, mask_passes=1):
    model.eval()
    total = 0.0
    for sample in samples:
        image, truth = load_sample(sample)
        with autocast(device, precision):
            total += float(sample_loss(model, cache, sample, np.array(image), truth, tight_box(truth),
                                       mask_passes=mask_passes, loss=loss))
    return total / len(samples)


def train(args):
    seed = args.seed
    trial = trial_settings(args.trial)
    consistency_weight = PAIRED_INTERVENTIONS.get(trial.training_intervention)
    crop_training = trial.training_intervention == "train_crop"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    args.run.mkdir(parents=True, exist_ok=True)
    base_hash = file_hash(args.base)
    model = build_model(args.base, args.experiment, device, activation_checkpointing=args.recompute,
                        variant=trial.model_variant)
    cache = None
    if args.cache is not None and args.experiment != "E3":
        cache = EmbeddingCache(base_hash, args.precision, args.cache, model, device)
    prompts = read_prompts(args.val_prompts, args.data_root)
    if args.experiment == "E0":
        evaluate_rows(
            model, prompts, device=device, precision=args.precision, cache=cache,
            output=args.run / "validation", preview=20, mask_passes=args.mask_passes,
        )
        return

    samples = read_split(args.data_root, "train")
    if args.train_limit is not None:
        samples = epoch_order(samples, seed=seed, epoch=0)[:args.train_limit]
    augmentation = TrialAugmentation(samples, seed) if trial.color_exchange else None
    sample_weights = LowFillLossWeights(samples) if trial.low_fill_weight else None
    loss_mode = trial.loss or args.loss
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    learning_rate_scale = args.learning_rate / DEFAULT_LEARNING_RATE
    config = {
        "sam_revision": SAM_REVISION,
        "base_sha256": base_hash,
        "experiment": args.experiment,
        "seed": seed,
        "image_size": 1024,
        "batch_size": 1,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "learning_rate": args.learning_rate,
        "loss": "Dice+BCE",
        "training_prompt": "exact" if args.experiment == "E1" else "jitter_10_percent",
        "selection": "validation jitter Dice, earlier checkpoint wins ties",
        "lora": {"rank": 4, "alpha": 4, "targets": ["Q", "V"], "block_count": 12}
        if args.experiment == "E3" else None,
        "precision": args.precision,
        "activation_checkpointing": args.recompute,
        "train_samples": len(samples),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_split_sha256": file_hash(args.data_root / "splits" / "train.txt"),
        "validation_prompts_sha256": file_hash(args.val_prompts),
    }
    if args.init_weights is not None:
        config["init_weights_sha256"] = file_hash(args.init_weights)
    if args.mask_passes != 1:
        config["mask_passes"] = args.mask_passes
    if args.loss == "boundary_bce":
        config["loss"] = "Dice+boundary-weighted BCE"
        config["boundary_bce"] = {
            "mask_long_edge": BOUNDARY_LONG_EDGE,
            "mask_resize": "area",
            "mean_kernel": BOUNDARY_KERNEL,
            "count_include_pad": False,
            "restore_resize": "bilinear, align_corners=False",
            "strength": BOUNDARY_STRENGTH,
            "reduction": "weighted sum / sum of weights",
        }
    if args.trial:
        config["trials"] = sorted(args.trial)
        if augmentation is not None:
            config["color_exchange"] = {"space": "Lab", "probability": 0.5, "strength": 0.5}
        if trial.loss == "hard_background":
            config["loss"] = "Dice+BCE+0.2*box_background_BCE(p^2 weighted)"
        if trial.loss == "uncertain_points":
            config["loss"] = "Dice+sampled BCE (4096 points, 0.75 uncertain, oversampling 3)"
        if trial.cosine:
            config["schedule"] = {"name": "cosine", "min_lr": COSINE_MIN_LEARNING_RATE * learning_rate_scale,
                                  "total_updates": len(samples) * args.epochs}
        if trial.model_variant != "standard":
            config["model_variant"] = trial.model_variant
        if sample_weights is not None:
            config["low_fill_weight"] = {
                "threshold": 0.6,
                "relative_weight": 1.5,
                "normalizer": sample_weights.normalizer,
                "count": sample_weights.low_count,
                "total_images": sample_weights.sample_count,
            }
        if trial.loose_boxes:
            config["training_prompt"] = "jitter_10_percent_with_loose_boxes"
            config["loose_boxes"] = {
                "probability": LOOSE_BOX_PROBABILITY,
                "min_fraction": LOOSE_BOX_MIN_FRACTION,
                "max_fraction": LOOSE_BOX_MAX_FRACTION,
                "distribution": "independent uniform outward per edge",
                "fraction_reference": "inclusive tight-box width or height",
                "rounding": "nearest pixel, ties to even",
                "bounds": "clip to original image",
                "random_key": f"{LOOSE_BOX_VERSION}:seed:epoch:image_id (SHA-256)",
                "fallback": "jitter_10_percent with original random key",
            }
        if consistency_weight is not None:
            config["training_prompt"] = "jitter_10_percent_or_paired_exact_and_loose"
            config["paired_boxes"] = {
                "probability": LOOSE_BOX_PROBABILITY,
                "min_fraction": LOOSE_BOX_MIN_FRACTION,
                "max_fraction": LOOSE_BOX_MAX_FRACTION,
                "distribution": "independent uniform outward per edge",
                "random_key": f"{LOOSE_BOX_VERSION}:seed:epoch:image_id (SHA-256)",
                "paired_mask_weights": [0.5, 0.5],
                "background_consistency_weight": consistency_weight,
                "background_consistency": "mean squared positive probability increase over detached exact prediction "
                                          "on target background inside the widened box",
            }
        if crop_training:
            config["train_crop"] = {
                "probability": CROP_PROBABILITY,
                "min_fraction": CROP_MIN_FRACTION,
                "max_fraction": CROP_MAX_FRACTION,
                "context_fraction": CROP_CONTEXT_FRACTION,
                "fallback_fraction": CROP_FALLBACK_FRACTION,
                "context": "union of tight and jittered boxes, clipped at original image bounds",
                "random_key": f"{CROP_VERSION}:seed:epoch:image_id (first 64 bits of SHA-256)",
            }
    last = args.run / "last.pt"
    history = []
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError("Run settings and input hashes must match the saved checkpoint.")
        model.load_delta_state_dict(checkpoint["delta"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        print(f"Resumed from epoch {len(history)} ({last})", flush=True)
    elif last.exists():
        raise FileExistsError(f"{last} exists; use --resume or choose a different run directory.")
    elif args.init_weights is not None:
        load_initial_weights(args.init_weights, model, base_hash=base_hash, seed=seed)
    write_json(args.run / "config.json", config)

    initial_loss = None
    if args.overfit:
        initial_loss = subset_loss(model, cache, samples, device, args.precision, args.loss,
                                   mask_passes=args.mask_passes)
    audit = args.audit and not (args.run / "gradient_audit.json").exists()
    if audit:
        initial_active = model.delta_state_dict()
        initial_frozen = frozen_fingerprint(model)
        nonzero_gradients = set()
    for epoch in range(len(history) + 1, args.epochs + 1):
        begin = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        total = 0.0
        intervention_samples = 0
        for step, sample in enumerate(epoch_order(samples, seed=seed, epoch=epoch), start=1):
            image, truth = load_sample(sample)
            box = training_box(args.experiment, sample, truth, seed, epoch, loose_boxes=trial.loose_boxes)
            if augmentation is not None:
                image = augmentation(image, sample, epoch)
            pixels = np.array(image)
            wide_box = None
            if consistency_weight is not None:
                exact_box = tight_box(truth)
                wide_box = training_loose_box(exact_box, image.size, seed=seed, epoch=epoch, image_id=sample.image_id)
                intervention_samples += wide_box is not None
            if crop_training:
                original_shape = truth.shape
                pixels, truth, box = training_crop(pixels, truth, box, seed=seed, epoch=epoch, image_id=sample.image_id)
                intervention_samples += truth.shape != original_shape
            if trial.cosine:
                update = (epoch - 1) * len(samples) + step - 1
                for group in optimizer.param_groups:
                    group["lr"] = cosine_learning_rate(update, config["schedule"]["total_updates"]) * learning_rate_scale
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, args.precision):
                if wide_box is None:
                    loss = sample_loss(model, cache, sample, pixels, truth, box,
                                       mask_passes=args.mask_passes, loss=loss_mode, seed=seed, epoch=epoch)
                else:
                    loss = paired_box_loss(model, pixels, truth, exact_box, wide_box,
                                           consistency_weight=consistency_weight)
                if sample_weights is not None:
                    loss = loss * sample_weights[sample.image_id]
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, sample {sample.image_id}.")
            loss.backward()
            if audit:
                for name, parameter in model.named_parameters():
                    gradient = parameter.grad
                    if gradient is not None:
                        if not parameter.requires_grad or not torch.isfinite(gradient).all():
                            raise RuntimeError(f"Invalid gradient on {name}")
                        if torch.count_nonzero(gradient):
                            nonzero_gradients.add(name)
            optimizer.step()
            if audit and step == 2:
                final_active = model.delta_state_dict()
                changed = sorted(name for name in initial_active if not torch.equal(initial_active[name], final_active[name]))
                frozen_unchanged = initial_frozen == frozen_fingerprint(model)
                lora_names = {name for name in initial_active if ".attn.qkv." in name}
                if not any("mask_decoder" in name for name in changed) or not frozen_unchanged:
                    raise RuntimeError("The decoder must update and all frozen parameters must stay unchanged.")
                if args.experiment == "E3" and (
                    len(lora_names) != 48 or not lora_names.issubset(changed)
                    or not lora_names.issubset(nonzero_gradients)
                ):
                    raise RuntimeError("All 48 Q/V LoRA tensors must receive gradients and update.")
                if trial.model_variant != "standard":
                    variant_names = {name for name in initial_active
                                     if "image_encoder.neck." in name or name.startswith("hq_refiner.")}
                    if not variant_names or not variant_names.issubset(nonzero_gradients & set(changed)):
                        raise RuntimeError(f"Incomplete {trial.model_variant} parameter update.")
                write_json(args.run / "gradient_audit.json", {
                    "optimizer_steps": 2, "frozen_parameters_unchanged": frozen_unchanged,
                    "updated_parameters": changed, "nonzero_gradients": sorted(nonzero_gradients),
                })
                audit = False
            total += loss_value
            if step == 1 or step % 100 == 0:
                print(f'{args.experiment} epoch {epoch} {step}/{len(samples)} loss={total / step:.5f}', flush=True)
        train_seconds = perf_counter() - begin
        if args.overfit:
            print(f"Smoke epoch {epoch} mean loss {total / len(samples):.6f}", flush=True)
            continue
        scores = evaluate_rows(model, prompts, device=device, precision=args.precision, cache=cache,
                               mask_passes=args.mask_passes)
        row = {
            "epoch": epoch, "train_loss": total / len(samples), "train_seconds": train_seconds,
            "total_seconds": perf_counter() - begin,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None,
            "exact_dice": scores["exact"]["dice"], "exact_iou": scores["exact"]["iou"],
            "jitter_dice": scores["jitter"]["dice"], "jitter_iou": scores["jitter"]["iou"],
        }
        if trial.cosine:
            row["last_learning_rate"] = optimizer.param_groups[0]["lr"]
        if consistency_weight is not None:
            row["paired_samples"] = intervention_samples
        if crop_training:
            row["cropped_samples"] = intervention_samples
        print(json.dumps(row), flush=True)
        state = {
            "experiment": args.experiment, "sam_revision": SAM_REVISION, "base_sha256": base_hash,
            "config": config, "epoch": epoch, "delta": model.delta_state_dict(),
        }
        if trial.model_variant != "standard":
            state["variant"] = trial.model_variant
        if args.mask_passes != 1:
            state["mask_passes"] = args.mask_passes
        best = max((item["jitter_dice"] for item in history), default=None)
        if better_checkpoint(row["jitter_dice"], best):
            save_checkpoint(args.run / "best.pt", state)
        history.append(row)
        save_checkpoint(last, dict(state, optimizer=optimizer.state_dict(), history=history))
        with (args.run / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
    if args.overfit:
        final_loss = subset_loss(model, cache, samples, device, args.precision, args.loss,
                                 mask_passes=args.mask_passes)
        write_json(args.run / "overfit.json", {"samples": [s.image_id for s in samples],
                   "loss_before": initial_loss, "loss_after": final_loss, "epochs": args.epochs})
        if final_loss >= initial_loss:
            raise RuntimeError("The small-sample loss did not drop.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("E0", "E1", "E2", "E3"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--val-prompts", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--loss", choices=("dice_bce", "boundary_bce"), default="dice_bce")
    parser.add_argument("--trial", action="append", choices=TRIALS, default=[])
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--mask-passes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.train_limit is not None and args.train_limit < 2:
        parser.error("epochs must be positive and train-limit, if provided, must be at least 2.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be positive and finite.")
    if args.init_weights is not None and args.experiment == "E0":
        parser.error("init-weights requires a trainable experiment.")
    if args.overfit and (args.train_limit is None or args.resume or args.experiment == "E0"):
        parser.error("overfit requires a capped, fresh E1–E3 run.")
    if args.trial and (args.experiment != "E3" or args.loss != "dice_bce" or args.overfit):
        parser.error("trial interventions require E3 with the default loss and no overfit check.")
    try:
        trial = trial_settings(args.trial)
    except ValueError as error:
        parser.error(str(error))
    if args.mask_passes == 2 and (args.loss != "dice_bce" or trial.loss is not None):
        parser.error("Two-pass training requires the default dense Dice+BCE loss.")
    if args.mask_passes == 2 and trial.training_intervention is not None:
        parser.error("Paired box and crop trials require single-pass training.")
    train(args)


if __name__ == "__main__":
    main()
