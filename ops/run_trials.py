"""Run the six E3 trials on the single GPU, then confirm eligible candidates."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


REVISION = "6fdee8f2727f4506cfbbe553e23b895e27956588"
TRIALS = ("color_exchange", "hard_background", "uncertain_points", "neck_norm", "hq_fusion", "cosine")
SEEDS = (42, 2026, 3407)
SOURCE = Path(__file__).resolve().parents[1]


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_module(module, arguments, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{module} {log.relative_to(Path.cwd())}", flush=True)
    with log.open("ab") as stream:
        result = subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                                stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"{module} exited {result.returncode}. See {log}.")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_training(folder, expected_epochs):
    import torch

    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    history = rows(folder / "history.csv")
    if [int(row["epoch"]) for row in history] != list(range(1, expected_epochs + 1)):
        raise ValueError(f"Missing training epochs in {folder}.")
    selected = max(history, key=lambda row: float(row["jitter_dice"]))
    assert best["epoch"] == int(selected["epoch"]) and last["epoch"] == expected_epochs
    assert len(last["history"]) == expected_epochs and last["config"] == best["config"]
    assert "optimizer" in last and best["base_sha256"] == last["base_sha256"]
    audit = json.loads((folder / "gradient_audit.json").read_text(encoding="utf-8"))
    assert audit["frozen_parameters_unchanged"] and len(audit["updated_parameters"]) > 48


class TrialQueue:
    def __init__(self, project, run_root):
        self.project = project
        self.root = run_root
        self.base = project / "checkpoints/sam_vit_b_01ec64.pth"
        self.dataset = project / "dataset"
        self.baseline = project / "outputs/E3"
        self.prompts = run_root / "val_prompts.csv"
        self.manifest = SOURCE / "val_groups.csv"
        self.train_env = os.environ | {
            "PYTHONPATH": f"{SOURCE}:{project / 'vendor' / ('segment-anything-' + REVISION)}",
            "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        self.score_env = self.train_env | {"NVIDIA_TF32_OVERRIDE": "0"}
        self.failed = {}
        failure_file = self.root / "failures.json"
        if failure_file.exists():
            self.failed.update(json.loads(failure_file.read_text(encoding="utf-8")))

    def verify_inputs(self):
        expected = {
            self.base: "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
            self.baseline / "best.pt": "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990",
            self.dataset / "splits/train.txt": "be1b2e75e329a58ed9084b446f5a1ee8dd78ae63ab7eccc8515d2c85d283e8e3",
            self.dataset / "splits/val.txt": "bc235a15ecd4ec056407d2d244b96e25f5ef50ade7c062755f8954798527d4f3",
            self.project / "outputs/val_prompts.csv": "1df5677665e5e39c72268d1eefb3280d6b75035e3ee3aaa3b5e4571a1c664342",
        }
        for path, digest in expected.items():
            if file_digest(path) != digest:
                raise ValueError(f"Input SHA-256 mismatch: {path}")
        if (self.dataset / "splits/test.txt").exists():
            raise ValueError("Expected the isolated train/validation dataset.")
        shutil.copyfile(self.project / "outputs/val_prompts.csv", self.prompts)
        shutil.copyfile(self.manifest, self.root / "val_groups.csv")
        expected[self.root / "val_groups.csv"] = file_digest(self.manifest)
        write_json(self.root / "input_hashes.json", {str(path): digest for path, digest in expected.items()})
        shutil.copyfile(self.baseline / "history.csv", self.root / "reference_history.csv")
        shutil.copyfile(self.baseline / "config.json", self.root / "reference_config.json")
        with self.prompts.open("rb") as prompts:
            short = b"".join(prompts.readline() for _ in range(3))
        (self.root / "smoke_prompts.csv").write_bytes(short)
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                           "--format=csv,noheader"], text=True)
        version = subprocess.check_output([sys.executable, "-c", "import torch; assert torch.cuda.is_available() "
                                           "and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda)"], text=True)
        (self.root / "environment.txt").write_text(devices + version, encoding="utf-8")

    def train(self, folder, arm, seed, components, *, smoke):
        if (folder / "training_verified.json").exists():
            return
        arguments = ["--base", self.base, "--data-root", self.dataset, "--experiment", "E3",
                     "--precision", "bf16", "--seed", seed, "--audit"]
        for intervention in components:
            arguments.extend(["--trial", intervention])
        epochs = 1 if smoke else 5
        prompts = self.root / "smoke_prompts.csv" if smoke else self.prompts
        arguments.extend(["--run", folder, "--val-prompts", prompts, "--epochs", epochs])
        if smoke:
            arguments.extend(["--train-limit", 8])
        if (folder / "last.pt").exists():
            arguments.append("--resume")
        run_module("sam_polyp.train", arguments, folder / "train.log", self.train_env)
        verify_training(folder, epochs)
        write_json(folder / "training_verified.json", {"epochs": epochs, "arm": arm, "seed": seed})

    def score(self, folder, weights, *, smoke, manifest=None):
        if (folder / "score_verified.json").exists():
            return
        prompts = manifest if manifest is not None else (self.root / "smoke_prompts.csv" if smoke else self.prompts)
        arguments = ["score", "--base", self.base, "--data-root", self.dataset, "--precision", "fp32",
                     "--boundary-iou", "--save-masks", "--manifest", prompts, "--weights", weights,
                     "--output", folder]
        run_module("sam_polyp.evaluate", arguments, folder / "score.log", self.score_env)
        metrics = rows(folder / "metrics.csv")
        expected = rows(prompts)
        columns = ("image_id", "instance_id", "condition", "x0", "y0", "x1", "y1")
        key = lambda row: tuple(row[column] for column in columns[:3]) + tuple(float(row[column]) for column in columns[3:])
        assert len(metrics) == (2 if smoke else 300)
        assert [key(row) for row in metrics] == [key(row) for row in expected]
        assert all((folder / row["mask_path"]).is_file() for row in metrics)
        write_json(folder / "score_verified.json", {"rows": len(metrics), "weights_sha256": file_digest(weights)})

    def run_one(self, arm, seed, components=()):
        try:
            if arm == "baseline" and seed == 42:
                weights = self.baseline / "best.pt"
            else:
                if seed == 42:
                    smoke = self.root / "smoke" / arm
                    self.train(smoke / "train", arm, seed, components, smoke=True)
                    self.score(smoke / "reload", smoke / "train/best.pt", smoke=True)
                folder = self.root / "training" / arm / str(seed)
                self.train(folder, arm, seed, components, smoke=False)
                weights = folder / "best.pt"
            folder = self.root / "scores" / arm / str(seed)
            self.score(folder, weights, smoke=False)
            if arm == "baseline" and seed == 42:
                value = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["jitter"]["dice"]
                if abs(value - 0.9301601059297029) > 0.00001:
                    raise ValueError(f"Historical FP32 E3 did not reproduce: {value:.8f}")
        except (RuntimeError, ValueError, OSError, AssertionError) as error:
            case = f"{arm}:{seed}"
            self.failed[case] = f"{type(error).__name__}: {error}"
            write_json(self.root / "failures.json", self.failed)
            print(f"FAILED {case} {self.failed[case]}", flush=True)
            if arm == "baseline":
                raise
            return False
        self.failed.pop(f"{arm}:{seed}", None)
        write_json(self.root / "failures.json", self.failed)
        print(f"COMPLETED {arm}:{seed}", flush=True)
        return True

    def analyze(self, phase):
        destination = self.root / f"{phase}.json"
        arguments = ["--run-root", self.root, "--val-prompts", self.prompts, "--split-manifest",
                     self.root / "val_groups.csv", "--phase", phase, "--output", destination]
        for failed in sorted(self.failed):
            arguments.extend(["--failed-run", failed])
        run_module("ops.summarize_trials", arguments, self.root / "analysis.log", self.train_env)
        report = json.loads(destination.read_text(encoding="utf-8"))
        print(f"{phase.upper()} {json.dumps({name: report[name] for name in ('shortlist', 'confirmed', 'winner', 'combo_components') if name in report})}", flush=True)
        return report

    def run(self, phase):
        self.verify_inputs()
        self.run_one("baseline", 42)
        for arm in TRIALS:
            self.run_one(arm, 42, (arm,))
        if phase == "first_pass":
            return
        screened = self.analyze("screen")
        for seed in SEEDS[1:] if screened["shortlist"] else ():
            self.run_one("baseline", seed)
            for arm in screened["shortlist"]:
                self.run_one(arm, seed, (arm,))
        confirmed = self.analyze("confirm")
        components = confirmed.get("combo_components")
        if components:
            for seed in SEEDS:
                self.run_one("combo", seed, components)
            self.analyze("combo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--phase", choices=("first_pass", "all"), default="all")
    args = parser.parse_args()
    project, root = args.project.resolve(strict=True), args.run_root.resolve(strict=True)
    os.chdir(root)
    try:
        TrialQueue(project, root).run(args.phase)
    except Exception as error:
        print(f"STOPPED {type(error).__name__}: {error}", flush=True)
        raise


if __name__ == "__main__":
    main()
