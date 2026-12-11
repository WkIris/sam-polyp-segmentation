"""Screen and conditionally repeat matched paired-box and crop continuations."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

from ops.run_refinement import FROZEN_WEIGHTS, RefinementQueue
from ops.run_trials import SEEDS, file_digest, rows, run_module, verify_training, write_json
from ops.summarize_trials import row_key


TREATMENTS = {"pair_control": "paired_boxes", "pair_consistency": "paired_background", "crop": "train_crop"}
STRESS_SHA256 = "77b4a21dc784a3ac9e531a276b8b9565ba15eddd30221ffb9261da425561ef1b"
COMPUTE_LIMIT_SECONDS = 90 * 60


class ZoomPairQueue(RefinementQueue):
    def __init__(self, project, root):
        super().__init__(project, root)
        self.archive = project / "outputs/E3_candidate_followup_20261130"
        self.stress = root / "stress_prompts.csv"

    def setup(self):
        self.verify_inputs()
        self.check_frozen_weights()
        if (self.archive / "exit.status").read_text().strip() != "0":
            raise ValueError("The archived controls did not complete successfully.")
        for name in ("val_prompts.csv", "val_groups.csv"):
            if file_digest(self.root / name) != file_digest(self.archive / name):
                raise ValueError(f"The archived control uses a different {name}.")
        if file_digest(self.archive / self.stress.name) != STRESS_SHA256:
            raise ValueError("The archived stress manifest changed.")
        shutil.copyfile(self.archive / self.stress.name, self.stress)
        self.copy_controls()
        self.run_info["gpu"] = (self.root / "environment.txt").read_text().splitlines()[0]
        write_json(self.root / "run_info.json", self.run_info)

    def copy_controls(self):
        for arm in ("e3", "continued", "loose"):
            for seed in SEEDS:
                if arm == "e3":
                    digest = FROZEN_WEIGHTS["baseline"][seed]
                    if file_digest(self.weight_path("baseline", seed)) != digest:
                        raise ValueError(f"The original E3 weight changed for {seed}.")
                else:
                    trained = self.archive / "training" / arm / str(seed)
                    config = json.loads((trained / "config.json").read_text())
                    expected_trials = ["neck_norm"] if arm == "continued" else ["loose_boxes", "neck_norm"]
                    if (config["trials"] != expected_trials or config["seed"] != seed
                            or config["init_weights_sha256"] != FROZEN_WEIGHTS["cosine_neck"][seed]
                            or config["learning_rate"] != 1e-5 or config["train_samples"] != 700
                            or config["precision"] != "bf16" or config.get("mask_passes", 1) != 1
                            or [int(row["epoch"]) for row in rows(trained / "history.csv")] != [1, 2, 3]):
                        raise ValueError(f"The archived control does not match this budget: {arm}:{seed}.")
                    digest = file_digest(trained / "best.pt")
                protocols = [("scores", self.prompts)]
                if arm == "loose":
                    protocols.append(("stress_scores", self.stress))
                for tree, manifest in protocols:
                    relative = Path(tree) / arm / str(seed)
                    source = self.archive / relative
                    receipt = json.loads((source / "score_verified.json").read_text())
                    if (receipt["weights_sha256"] != digest or receipt["rows"] != 300
                            or receipt.get("mask_passes", 1) != 1
                            or list(map(row_key, rows(source / "metrics.csv"))) != list(map(row_key, rows(manifest)))):
                        raise ValueError(f"Invalid archived result {relative}.")
                    shutil.copytree(source, self.root / relative, dirs_exist_ok=True)

    def smoke_resume(self, arm):
        folder = self.root / "smoke" / arm / "42"
        arguments = ["--base", self.base, "--data-root", self.dataset, "--experiment", "E3", "--precision", "bf16",
                     "--seed", 42, "--audit", "--init-weights", self.weight_path("cosine_neck", 42),
                     "--learning-rate", "1e-5", "--run", folder, "--val-prompts", self.root / "smoke_prompts.csv",
                     "--train-limit", 16, "--trial", "neck_norm", "--trial", TREATMENTS[arm]]
        if (folder / "resume_verified.json").exists():
            return
        receipt = folder / "first_epoch.json"
        if not (folder / "last.pt").exists():
            run_module("sam_polyp.train", [*arguments, "--epochs", 1], folder / "train.log", self.train_env)
        if not receipt.exists():
            verify_training(folder, 1)
            write_json(receipt, {"epoch": 1, "last_sha256": file_digest(folder / "last.pt")})
        run_module("sam_polyp.train", [*arguments, "--epochs", 2, "--resume"], folder / "train.log", self.train_env)
        verify_training(folder, 2)
        count_key = "cropped_samples" if arm == "crop" else "paired_samples"
        history = rows(folder / "history.csv")
        if not all(int(row[count_key]) > 0 for row in history):
            raise ValueError(f"Smoke run did not exercise the intervention in both epochs: {arm}.")
        if "Resumed from epoch 1" not in (folder / "train.log").read_text(encoding="utf-8"):
            raise ValueError(f"Resume cannot be verified for {arm}.")
        self.score(folder / "reload", folder / "best.pt", smoke=True)
        write_json(folder / "resume_verified.json", {"epochs": [1, 2], "second_sha256": file_digest(folder / "last.pt"),
                                                   count_key: [int(row[count_key]) for row in history]})

    def publish(self, arm, seed):
        retrieval = self.root / "retrieval"
        retrieval.mkdir(exist_ok=True)
        final = retrieval / f"{arm}-{seed}.tar.gz"
        temporary = final.with_suffix(".part")
        with tarfile.open(temporary, "w:gz", compresslevel=3) as bundle:
            for tree in ("training", "scores", "stress_scores", "smoke"):
                folder = self.root / tree / arm / str(seed)
                for source in sorted(folder.rglob("*")):
                    if source.is_file() and source.suffix != ".tmp" and not (tree == "smoke" and source.suffix == ".pt"):
                        bundle.add(source, arcname=source.relative_to(self.root).as_posix(), recursive=False)
        temporary.replace(final)

    def run_arm(self, arm, seed):
        ready = self.root / "retrieval" / f"{arm}-{seed}.tar.gz"
        if ready.exists():
            return
        if time.time() >= self.deadline:
            raise TimeoutError("The 90-minute cloud budget has expired.")
        if seed == 42 and arm != "pair_control":
            self.smoke_resume(arm)
        weights = self.warm_train(arm, seed, 1, smoke=False, treatment=(TREATMENTS[arm],))
        history = rows(weights.parent / "history.csv")
        count_key = "cropped_samples" if arm == "crop" else "paired_samples"
        if not all(0 < int(row[count_key]) < 700 for row in history):
            raise ValueError(f"Invalid realized training sample counts for {arm}:{seed}.")
        self.score(self.root / "scores" / arm / str(seed), weights, smoke=False)
        if arm != "crop":
            self.score(self.root / "stress_scores" / arm / str(seed), weights, smoke=False, manifest=self.stress)
        self.publish(arm, seed)
        self.failed.pop(f"{arm}:{seed}", None)
        write_json(self.root / "failures.json", self.failed)
        print(f"COMPLETED {arm}:{seed}", flush=True)

    def finish_arms(self, arms):
        for arm, seed in arms:
            try:
                self.run_arm(arm, seed)
            except (OSError, RuntimeError, ValueError, AssertionError) as error:
                self.failed[f"{arm}:{seed}"] = f"{type(error).__name__}: {error}"
                write_json(self.root / "failures.json", self.failed)
                print(f"FAILED {arm}:{seed} {error}", flush=True)
        if self.failed:
            raise RuntimeError(f"Unfinished runs: {', '.join(self.failed)}")

    def run(self):
        info_path = self.root / "run_info.json"
        self.run_info = json.loads(info_path.read_text()) if info_path.exists() else {
            "started": datetime.now(timezone.utc).isoformat(), "compute_limit_seconds": COMPUTE_LIMIT_SECONDS,
        }
        start = datetime.fromisoformat(self.run_info["started"]).timestamp()
        self.deadline = start + COMPUTE_LIMIT_SECONDS
        self.run_info["status"] = "running"
        write_json(info_path, self.run_info)
        write_json(self.root / "failures.json", self.failed)
        try:
            self.setup()
            self.finish_arms((arm, 42) for arm in TREATMENTS)
            from ops.summarize_zoom_pair import summarize_zoom_pair

            screened = summarize_zoom_pair(self.root, phase="screen")
            write_json(self.root / "screen.json", screened)
            selected = screened["eligible_arms"]
            print(f"SCREEN repeat={','.join(selected) or 'none'}", flush=True)
            repeated = [arm for arm in TREATMENTS if arm in selected or (arm == "pair_control" and "pair_consistency" in selected)]
            self.finish_arms((arm, seed) for seed in SEEDS[1:] for arm in repeated)
            write_json(self.root / "final.json", summarize_zoom_pair(self.root, phase="confirm"))
            self.run_info["status"] = "completed"
        finally:
            self.run_info["elapsed_seconds"] = round(time.time() - start, 2)
            if self.run_info["status"] == "running":
                self.run_info["status"] = "incomplete"
            write_json(info_path, self.run_info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    project, root = args.project.resolve(strict=True), args.run_root.resolve(strict=True)
    os.chdir(root)
    ZoomPairQueue(project, root).run()


if __name__ == "__main__":
    main()
