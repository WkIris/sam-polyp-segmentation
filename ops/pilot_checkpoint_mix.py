"""Measure existing SAM weight fusion and fixed left-right mirror inference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ops.summarize_trials import SEEDS, read_csv, row_key
from sam_polyp.data import read_prompts
from sam_polyp.evaluate import evaluate_rows, file_hash, load_for_inference


CONDITIONS = ("exact", "jitter", "loose15", "loose30")
FILES = ("val_prompts.csv", "stress_prompts.csv")
EXPECTED = ("1df5677665e5e39c72268d1eefb3280d6b75035e3ee3aaa3b5e4571a1c664342",
            "77b4a21dc784a3ac9e531a276b8b9565ba15eddd30221ffb9261da425561ef1b")


def mix_factors(left_down, left_up, right_down, right_up):
    """Average the effective LoRA updates and retain the optimal rank-four part."""
    rank = left_down.shape[0]
    down = torch.cat((left_down.double(), right_down.double()), dim=0)
    up = torch.cat((left_up.double(), right_up.double()), dim=1) / 2
    q_up, r_up = torch.linalg.qr(up, mode="reduced")
    q_down, r_down = torch.linalg.qr(down.T, mode="reduced")
    left, singular, right = torch.linalg.svd(r_up @ r_down.T, full_matrices=False)
    root = singular[:rank].sqrt()
    compressed_up = ((q_up @ left[:, :rank]) * root[None, :]).to(left_up.dtype)
    compressed_down = (root[:, None] * (right[:rank] @ q_down.T)).to(left_down.dtype)
    discarded = (singular[rank:].norm() / singular.norm().clamp_min(1e-30)).item()
    return compressed_down, compressed_up, discarded


def build_mixture(archive, seed, destination):
    names = ("continued", "loose")
    files = [archive / "training" / name / str(seed) / "best.pt" for name in names]
    hashes = [file_hash(path) for path in files]
    for arm, digest in zip(names, hashes):
        for directory in ("scores", "stress_scores"):
            receipt = json.loads((archive / directory / arm / str(seed) / "score_verified.json").read_text())
            if receipt["weights_sha256"] != digest:
                raise ValueError(f"Prior scores used a different {arm} checkpoint for {seed}.")
    left, right = [torch.load(path, map_location="cpu", weights_only=True) for path in files]
    for key in ("base_sha256", "sam_revision", "experiment", "variant"):
        if left[key] != right[key]:
            raise ValueError(f"Checkpoints disagree on {key}.")
    if left["experiment"] != "E3" or left["variant"] != "neck_norm":
        raise ValueError("Expected the E3 variant that trains the encoder's final normalization.")
    for key in ("init_weights_sha256", "lora", "seed", "train_split_sha256", "validation_prompts_sha256"):
        if left["config"][key] != right["config"][key]:
            raise ValueError(f"Checkpoints disagree on {key}.")
    if left["config"]["seed"] != seed or left["config"]["lora"]["rank"] != 4 or left["config"]["lora"]["alpha"] != 4:
        raise ValueError("The LoRA scale must be identical and equal to one.")
    a, b = left["delta"], right["delta"]
    if a.keys() != b.keys() or any(a[key].shape != b[key].shape or a[key].dtype != b[key].dtype for key in a):
        raise ValueError("The trainable tensor names, shapes and types must match.")
    fused = {name: torch.lerp(tensor, b[name], 0.5) for name, tensor in a.items() if ".attn.qkv." not in name}
    errors = {}
    for down in sorted(name for name in a if name.endswith(("q_down.weight", "v_down.weight"))):
        up = down.replace("_down.weight", "_up.weight")
        fused[down], fused[up], errors[down] = mix_factors(a[down], a[up], b[down], b[up])
    if len(errors) != 24 or a.keys() != fused.keys() or max(errors.values()) >= 0.001:
        raise ValueError("The rank-four fusion did not cover all adapters within 0.1% relative residual.")
    receipt = {"seed": seed, "coefficient_loose": 0.5, "source_sha256": dict(zip(names, hashes)),
               "relative_residual_by_lora_projection": errors}
    record = {key: left[key] for key in ("base_sha256", "sam_revision", "experiment", "variant")}
    record.update(delta=fused, merge=receipt)
    torch.save(record, destination)
    return receipt


def mirror_box(box, width):
    x0, y0, x1, y1 = box
    return width - 1 - x1, y0, width - 1 - x0, y1


class MirroredModel:
    def __init__(self, original):
        self.original = original

    def eval(self):
        self.original.eval()

    def encode(self, image):
        return self.original.encode(image), self.original.encode(np.ascontiguousarray(image[:, ::-1]))

    def decode(self, embeddings, size, box):
        original, mirror = embeddings
        first = self.original.decode(original, size, box)
        second = self.original.decode(mirror, size, mirror_box(box, size[1]))
        return torch.lerp(first, second.flip((-1,)), 0.5)


def save_receipt(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def evaluate(model, prompts, output, seed, weight, device):
    started = perf_counter()
    summary = evaluate_rows(model, prompts, device=device, precision="fp32", output=output,
                            with_boundary_iou=True, preview=6, save_masks=True)
    elapsed = perf_counter() - started
    save_receipt(output / "score_verified.json", {"seed": seed, "weights_sha256": file_hash(weight),
                                                 "rows": len(prompts), "elapsed_seconds": elapsed})
    print(output.name, seed, round(elapsed, 1), {key: round(100 * value["dice"], 4) for key, value in summary.items()}, flush=True)


def fixed_prompts(archive, dataset):
    if (dataset / "splits/test.txt").exists():
        raise ValueError("Use the isolated train/validation copy.")
    fields = {}
    for name, checksum in zip(FILES, EXPECTED):
        path = archive / name
        if file_hash(path) != checksum:
            raise ValueError(f"The fixed prompt file changed: {path}.")
        for prompt in read_prompts(path, dataset):
            fields.setdefault(prompt.sample.image_id, {})[prompt.condition] = prompt
    if len(fields) != 150 or any(set(values) != set(CONDITIONS) for values in fields.values()):
        raise ValueError("Expected four fixed prompts per each of 150 validation images.")
    return [values[key] for values in fields.values() for key in CONDITIONS]


def run(archive, dataset, base, output, *, mirror_seeds):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this validation probe.")
    device = torch.device("cuda")
    prompts = fixed_prompts(archive, dataset)
    output.mkdir(parents=True, exist_ok=True)
    save_receipt(output / "environment.json", {"gpu": torch.cuda.get_device_name(), "precision": "fp32",
                                               "tf32": False, "pytorch": torch.__version__})
    for seed in SEEDS:
        root = output / str(seed)
        root.mkdir(exist_ok=True)
        continued = archive / "training" / "continued" / str(seed) / "best.pt"
        if seed == SEEDS[0]:
            model = load_for_inference(base, continued, device)
            sample = prompts[0].sample.image_id
            evaluate(model, prompts[:4], root / "replay", seed, continued, device)
            archived = {row_key(row): row["mask_sha256"] for directory in ("scores", "stress_scores")
                        for row in read_csv(archive / directory / "continued" / str(seed) / "metrics.csv")
                        if row["image_id"] == sample}
            reloaded = {row_key(row): row["mask_sha256"] for row in read_csv(root / "replay/metrics.csv")}
            if archived != reloaded:
                raise ValueError("The local predictor did not reproduce all four archived masks.")
            del model
        if seed in mirror_seeds and not (root / "mirror/score_verified.json").is_file():
            model = load_for_inference(base, continued, device)
            evaluate(MirroredModel(model), prompts, root / "mirror", seed, continued, device)
            del model
        if not (root / "merge/score_verified.json").is_file():
            weight = root / "merged.pt"
            save_receipt(root / "merge_receipt.json", build_mixture(archive, seed, weight))
            model = load_for_inference(base, weight, device)
            evaluate(model, prompts, root / "merge", seed, weight, device)
            del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "dataset", "base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mirror-seeds", type=int, choices=SEEDS, nargs="+", default=[42])
    args = parser.parse_args()
    run(args.archive, args.dataset, args.base, args.output, mirror_seeds=args.mirror_seeds)


if __name__ == "__main__":
    main()
