"""Train and validate SAM on the team's fixed train/validation split."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from sam_polyp.data import jitter_box, load_sample, read_prompts, read_split, tight_box
from sam_polyp.evaluate import SAM_REVISION, autocast, evaluate_rows, file_hash
from sam_polyp.model import build_model
from sam_polyp.schedule import better_checkpoint, epoch_order


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def segmentation_loss(logits, truth):
    logits = logits.float()
    target = torch.as_tensor(truth, device=logits.device, dtype=torch.float32)
    probability = logits.sigmoid()
    dice_loss = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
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


def training_box(experiment, sample, truth, seed, epoch):
    exact = tight_box(truth)
    if experiment == "E1":
        return exact
    return jitter_box(truth, exact, seed=seed, key=f"train:{epoch}:{sample.image_id}")


def sample_logits(model, cache, sample, image, truth, box):
    if cache is None:
        return model(image, box)
    embedding = cache.get(sample, image)
    return model.decode(embedding, truth.shape, box)


@torch.no_grad()
def subset_loss(model, cache, samples, device, precision):
    model.eval()
    total = 0.0
    for sample in samples:
        image, truth = load_sample(sample)
        with autocast(device, precision):
            logits = sample_logits(model, cache, sample, np.array(image), truth, tight_box(truth))
            total += float(segmentation_loss(logits, truth))
    return total / len(samples)


def train(args):
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    args.run.mkdir(parents=True, exist_ok=True)
    base_hash = file_hash(args.base)
    model = build_model(args.base, args.experiment, device, activation_checkpointing=args.recompute)
    cache = None
    if args.cache is not None and args.experiment != "E3":
        cache = EmbeddingCache(base_hash, args.precision, args.cache, model, device)
    prompts = read_prompts(args.val_prompts, args.data_root)
    if args.experiment == "E0":
        evaluate_rows(
            model, prompts, device=device, precision=args.precision, cache=cache,
            output=args.run / "validation", preview=20,
        )
        return

    samples = read_split(args.data_root, "train")
    if args.train_limit is not None:
        samples = epoch_order(samples, seed=seed, epoch=0)[:args.train_limit]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    config = {
        "sam_revision": SAM_REVISION,
        "base_sha256": base_hash,
        "experiment": args.experiment,
        "seed": seed,
        "image_size": 1024,
        "batch_size": 1,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "learning_rate": 1e-4,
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
    write_json(args.run / "config.json", config)

    initial_loss = None
    if args.overfit:
        initial_loss = subset_loss(model, cache, samples, device, args.precision)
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
        for step, sample in enumerate(epoch_order(samples, seed=seed, epoch=epoch), start=1):
            image, truth = load_sample(sample)
            box = training_box(args.experiment, sample, truth, seed, epoch)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, args.precision):
                logits = sample_logits(model, cache, sample, np.array(image), truth, box)
                loss = segmentation_loss(logits, truth)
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
                encoder_names = [name for name in changed if "image_encoder" in name]
                encoder_gradients = [name for name in nonzero_gradients if "image_encoder" in name]
                if not any("mask_decoder" in name for name in changed) or not frozen_unchanged:
                    raise RuntimeError("The decoder must update and all frozen parameters must stay unchanged.")
                if args.experiment == "E3" and (len(encoder_names) != 48 or len(encoder_gradients) != 48):
                    raise RuntimeError("All 48 Q/V LoRA tensors must receive gradients and update.")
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
        scores = evaluate_rows(model, prompts, device=device, precision=args.precision, cache=cache)
        row = {
            "epoch": epoch, "train_loss": total / len(samples), "train_seconds": train_seconds,
            "total_seconds": perf_counter() - begin,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None,
            "exact_dice": scores["exact"]["dice"], "exact_iou": scores["exact"]["iou"],
            "jitter_dice": scores["jitter"]["dice"], "jitter_iou": scores["jitter"]["iou"],
        }
        print(json.dumps(row), flush=True)
        state = {
            "experiment": args.experiment, "sam_revision": SAM_REVISION, "base_sha256": base_hash,
            "config": config, "epoch": epoch, "delta": model.delta_state_dict(),
        }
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
        final_loss = subset_loss(model, cache, samples, device, args.precision)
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
    if args.overfit and (args.train_limit is None or args.resume or args.experiment == "E0"):
        parser.error("overfit requires a capped, fresh E1–E3 run.")
    train(args)


if __name__ == "__main__":
    main()
