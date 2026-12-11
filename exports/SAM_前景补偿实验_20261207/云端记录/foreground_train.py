"""Run matched E4 loose-box replay with a controlled foreground loss."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


MATCHED_SHA = "4b2672ef58533890cab0b3e414e7a75529bc549eefdaecb0ce45640aae957c76"
ARMS = ("baseline", "random", "hard")
LOSS_WEIGHT = 0.10


def selected_foreground(logits, truth, arm, seed, epoch, image_id):
    """Select ceil(n/5) GT positives in original resolution, as flat indices."""
    import torch

    if arm not in ("random", "hard") or tuple(truth.shape) != tuple(logits.shape):
        raise ValueError("Expected one original-size mask and a foreground selection arm")
    positive = np.flatnonzero(truth.reshape(-1))
    if not len(positive):
        raise ValueError("No foreground in a Kvasir training mask")
    n = (len(positive) + 4) // 5
    if arm == "random":
        key = f"foreground-v1:{seed}:{epoch}:{image_id}".encode()
        generator = np.random.default_rng(int.from_bytes(sha256(key).digest()[:16], "big"))
        selected = generator.choice(positive, n, replace=False)
        return torch.as_tensor(selected, dtype=torch.long, device=logits.device)
    ids = torch.as_tensor(positive, dtype=torch.long, device=logits.device)
    scores = logits.detach().reshape(-1).index_select(0, ids)
    # Stable sorting gives equal scores a reproducible raster-order tie break.
    order = torch.argsort(scores, stable=True)
    return ids.index_select(0, order[:n])


class ForegroundAudit:
    def __init__(self, arm, seed, epoch):
        self.arm, self.seed, self.epoch = arm, seed, epoch
        self.sequence = sha256()
        self.domain_counts = {"Kvasir": 0, "COCO": 0}
        self.selected = 0
        self.eligible = 0
        self.supervised_samples = 0
        self.sum_term = 0.0

    def loss(self, base_loss, logits, truth, record, box):
        import torch.nn.functional as F

        domain = record["domain"]
        self.domain_counts[domain] += 1
        row = [domain, str(record["image_id"]), str(record["instance_id"]), list(map(float, box))]
        self.sequence.update(json.dumps(row, separators=(",", ":")).encode() + b"\n")
        if domain == "COCO":
            return base_loss
        self.eligible += int(np.count_nonzero(truth))
        if self.arm == "baseline":
            return base_loss
        ids = selected_foreground(logits, truth, self.arm, self.seed, self.epoch, record["image_id"])
        positives = logits.float().reshape(-1).index_select(0, ids)
        # BCE-with-logits against foreground (target = 1).
        term = F.softplus(-positives).mean()
        self.selected += ids.numel()
        self.supervised_samples += 1
        self.sum_term += float(term.detach())
        return base_loss + LOSS_WEIGHT * term

    def summary(self, smoke):
        expected = {"Kvasir": 2, "COCO": 2} if smoke else {"Kvasir": 700, "COCO": 300}
        if self.domain_counts != expected:
            raise RuntimeError(f"Unexpected epoch sample counts: {self.domain_counts}")
        if self.supervised_samples != (0 if self.arm == "baseline" else expected["Kvasir"]):
            raise RuntimeError("Foreground sample count mismatch")
        average = self.sum_term / expected["Kvasir"]
        return dict(arm=self.arm, epoch=self.epoch, seed=self.seed, samples=self.domain_counts,
                    eligible_kvasir_pixels=self.eligible, selected_kvasir_pixels=self.selected,
                    kvasir_samples_with_extra_loss=self.supervised_samples,
                    mean_unweighted_extra_bce_per_kvasir=average,
                    mean_added_loss_per_kvasir=LOSS_WEIGHT * average,
                    ordered_images_and_boxes_sha256=self.sequence.hexdigest())


def adapted_code(path):
    """Adapt only the tagged lines of the previously sealed training loop."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != MATCHED_SHA:
        raise ValueError(f"Unexpected December 2 trainer at {path}")
    src = raw.decode("utf-8")
    changes = [
        ("    args.output.mkdir(parents=True, exist_ok=True)",
         "    config.update(foreground_config)\n"
         "    config['run_label'] += '_' + foreground_config['foreground_arm']\n"
         "    args.output.mkdir(parents=True, exist_ok=True)"),
        ("        before = model.delta_state_dict()",
         "        audit = ForegroundAudit(foreground_config['foreground_arm'], args.seed, epoch)\n"
         "        before = model.delta_state_dict()"),
        ("                loss = segmentation_loss(logits, truth)",
         "                loss = segmentation_loss(logits, truth)\n"
         "                loss = audit.loss(loss, logits, truth, record, box)"),
        ("        train_seconds = time.perf_counter() - start",
         "        write_json(args.output / f'foreground_epoch_{epoch}.json', audit.summary(args.smoke))\n"
         "        train_seconds = time.perf_counter() - start"),
    ]
    for old, new in changes:
        if src.count(old) != 1:
            raise ValueError(f"Missing or ambiguous old training instruction: {old}")
        src = src.replace(old, new)
    return compile(src, str(path), "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", "--root", type=Path, required=True,
                        help="December 2 project containing baseline/train_matched.py")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    matched = project / "baseline/train_matched.py"
    wrapper_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    config = dict(foreground_arm=args.arm, foreground_fraction=0.2,
                  foreground_fraction_rounding="ceil per Kvasir image",
                  foreground_aux_weight=0.0 if args.arm == "baseline" else LOSS_WEIGHT,
                  foreground_resolution="original HxW", foreground_domains=["Kvasir"],
                  foreground_source_sha256=wrapper_hash, matched_trainer_sha256=MATCHED_SHA,
                  endpoint_for_matched_comparison="epoch_3.pt")
    child_args = [str(matched), "--root", str(project), "--base", str(args.base.resolve()),
                  "--output", str(args.output.resolve()), "--mode", "replay", "--loose",
                  "--epochs", "3", "--lr", "1e-5", "--seed", str(args.seed)]
    for name in ("smoke", "resume", "verify_only"):
        if getattr(args, name):
            child_args.append("--" + name.replace("_", "-"))
    sys.path.insert(0, str(matched.parent))
    sys.argv = child_args
    namespace = dict(__file__=str(matched), __name__="__main__",
                     ForegroundAudit=ForegroundAudit, foreground_config=config)
    exec(adapted_code(matched), namespace)


if __name__ == "__main__":
    main()
