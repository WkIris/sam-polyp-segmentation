"""Evaluate fixed one-box refinement, conditionally train the matched control and candidate."""

import argparse
import json
import os
from pathlib import Path
import shutil

from ops.run_trials import SEEDS, TrialQueue, file_digest, rows, run_module, verify_training, write_json
from ops.summarize_refinement import summarize_refinement
from ops.summarize_trials import row_key


FROZEN_WEIGHTS = {
    "baseline": {
        42: "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990",
        2026: "b6a94bd5e0ca181b54f90855c8637ac4e5390894646fc84799dee553f2f0c9ec",
        3407: "de80d8a44382a2520bc85479e3af098975ceaae58b96e4570689567ac84dbb55",
    },
    "cosine_neck": {
        42: "ad7e3b2d98dc9326c938bbb02b5148cbbb9f97cd16f96b3b4ba52d6341e4a523",
        2026: "35d3bf19d7d147f3d5dae859cb5346b09c27da2cf2c15e1e544a59d36f4efce7",
        3407: "f27f0b322589c2519efde17411f6f3643bfaff3ee30faf3f68cd1fc19620a20a",
    },
}


class RefinementQueue(TrialQueue):
    def __init__(self, project, run_root):
        super().__init__(project, run_root)
        self.previous = project / "outputs/E3_combinations_20261129"

    def weight_path(self, arm, seed):
        if arm == "baseline" and seed == 42:
            return self.baseline / "best.pt"
        return self.previous / "training" / arm / str(seed) / "best.pt"

    def check_frozen_weights(self):
        if (self.previous / "exit.status").read_text().strip() != "0":
            raise ValueError("The parent experiment did not finish successfully.")
        manifest_digest = "ab01cbf65f33830d72e2f8bc54b9b9d68dfa73d717087d4a4e7dae9f83521899"
        if file_digest(self.root / "val_groups.csv") != manifest_digest:
            raise ValueError("The frozen validation group manifest changed.")
        checked = {}
        for arm, seeds in FROZEN_WEIGHTS.items():
            for seed, expected in seeds.items():
                weight = self.weight_path(arm, seed)
                verified_file = self.previous / f"scores/{arm}/{seed}/score_verified.json"
                prior = json.loads(verified_file.read_text())
                if file_digest(weight) != expected or prior["weights_sha256"] != expected or prior["rows"] != 300:
                    raise ValueError(f"Frozen weight or evidence receipt differs for {arm}:{seed}")
                checked[f"{arm}:{seed}"] = expected
        write_json(self.root / "reference_scores.json", checked)

    def score_pair(self, weights, seed, arms, *, historical=None):
        once, refined = arms
        paths = [self.root / "scores" / arm / str(seed) for arm in arms]
        if all((folder / "score_verified.json").is_file() for folder in paths):
            return
        working = self.root / "comparisons" / once / str(seed)
        arguments = ["score", "--base", self.base, "--data-root", self.dataset, "--precision", "fp32",
                     "--boundary-iou", "--save-masks", "--manifest", self.prompts, "--weights", weights,
                     "--output", working, "--mask-passes", 2, "--compare-passes"]
        run_module("sam_polyp.evaluate", arguments, working / "score.log", self.score_env)
        expected_keys = list(map(row_key, rows(self.prompts)))
        digest = file_digest(weights)
        for number, (arm, destination) in enumerate(zip(arms, paths), start=1):
            source = working / f"pass{number}"
            result = rows(source / "metrics.csv")
            if len(result) != 300 or list(map(row_key, result)) != expected_keys:
                raise ValueError(f"Result rows must match all fixed prompts: {arm}:{seed}")
            if number == 1 and historical is not None:
                original = rows(self.previous / "scores" / historical / str(seed) / "metrics.csv")
                keys = ("mask_sha256", "dice", "iou", "boundary_iou", "fp_pixels", "fn_pixels")
                if list(map(row_key, original)) != expected_keys or any(
                    any(left[key] != right[key] for key in keys) for left, right in zip(original, result)
                ):
                    raise ValueError(f"Archived one-pass output changed: {historical}:{seed}")
            if any(not (source / row["mask_path"]).is_file() for row in result):
                raise ValueError(f"Missing prediction in {source}")
            shutil.copytree(source, destination, dirs_exist_ok=True)
        shutil.copyfile(working / "timing.json", paths[0] / "timing.json")
        shutil.copyfile(working / "score.log", paths[0] / "score.log")
        for number, path in enumerate(paths, start=1):
            write_json(path / "score_verified.json", {"rows": 300, "weights_sha256": digest, "mask_passes": number})
        print(f"COMPLETED {once}/{refined}:{seed}", flush=True)

    def warm_train(self, arm, seed, passes, *, smoke, initial_arm="cosine_neck", treatment=()):
        folder = self.root / ("smoke" if smoke else "training") / arm / str(seed)
        weights = folder / "best.pt"
        if (folder / "training_verified.json").is_file():
            return weights
        epochs = 1 if smoke else 3
        initial = self.weight_path(initial_arm, seed)
        arguments = ["--base", self.base, "--data-root", self.dataset, "--experiment", "E3", "--precision", "bf16",
                     "--seed", seed, "--audit", "--init-weights", initial,
                     "--learning-rate", "1e-5", "--mask-passes", passes, "--run", folder,
                     "--val-prompts", self.root / "smoke_prompts.csv" if smoke else self.prompts,
                     "--epochs", epochs]
        for trial in ((*treatment, "neck_norm") if initial_arm == "cosine_neck" else treatment):
            arguments.extend(["--trial", trial])
        if smoke:
            arguments.extend(["--train-limit", 8])
        if (folder / "last.pt").is_file():
            arguments.append("--resume")
        run_module("sam_polyp.train", arguments, folder / "train.log", self.train_env)
        verify_training(folder, epochs)
        config = json.loads((folder / "config.json").read_text())
        if (config["init_weights_sha256"] != FROZEN_WEIGHTS[initial_arm][seed]
                or config["learning_rate"] != 1e-5 or config.get("mask_passes", 1) != passes
                or config["train_samples"] != (8 if smoke else 700)):
            raise ValueError(f"Unexpected warm-training configuration: {arm}:{seed}")
        write_json(folder / "training_verified.json", {"epochs": epochs, "seed": seed, "mask_passes": passes})
        return weights

    def warm_pair(self, seed):
        for arm, passes, scores in (("warm_control", 1, ("warm_control", "warm_control_twice")),
                                    ("warm_refined", 2, ("warm_refined_once", "warm_refined"))):
            if seed == 42:
                self.warm_train(arm, seed, passes, smoke=True)
            weights = self.warm_train(arm, seed, passes, smoke=False)
            self.score_pair(weights, seed, scores)

    def analyze(self, name, phase):
        report = summarize_refinement(self.root, phase=phase)
        write_json(self.root / name, report)
        print(f"{phase.upper()} {json.dumps({'eligible': report['eligible'], 'winner': report['winner']})}", flush=True)
        return report

    def run(self, *, frozen_only=False):
        self.verify_inputs()
        self.check_frozen_weights()
        write_json(self.root / "failures.json", {})
        for arm, score_arms in (("baseline", ("e3_once", "e3_refined")),
                                ("cosine_neck", ("combo_once", "combo_refined"))):
            for seed in SEEDS:
                self.score_pair(self.weight_path(arm, seed), seed, score_arms, historical=arm)
        frozen = self.analyze("screen.json", "frozen")
        eligible = frozen["eligible"]
        outcome = frozen
        if not eligible and not frozen_only:
            self.warm_pair(42)
            outcome = self.analyze("warm_screen.json", "warm_screen")
            if outcome["eligible"]:
                for seed in SEEDS[1:]:
                    self.warm_pair(seed)
                outcome = self.analyze("warm_confirm.json", "warm_confirm")
        winner = outcome["winner"]
        if winner in {"e3_refined", "combo_refined"}:
            source = self.weight_path("baseline" if winner == "e3_refined" else "cosine_neck", 42)
            folder = self.root / "training" / winner / "42"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, folder / "best.pt")
        write_json(self.root / "confirm.json", outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--frozen-only", action="store_true")
    args = parser.parse_args()
    project, root = args.project.resolve(strict=True), args.run_root.resolve(strict=True)
    os.chdir(root)
    RefinementQueue(project, root).run(frozen_only=args.frozen_only)


if __name__ == "__main__":
    main()
