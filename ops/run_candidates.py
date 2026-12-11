"""Repeat single-pass continuation and test stronger box perturbations."""

import argparse
import json
import os
from pathlib import Path
import shutil

from ops.run_refinement import FROZEN_WEIGHTS, RefinementQueue
from ops.run_trials import SEEDS, file_digest, rows, write_json
from ops.summarize_candidates import summarize_candidates
from ops.summarize_trials import row_key
from sam_polyp.data import make_stress_prompts


WARM42_SHA256 = "3cae941d26c4eea60ab7e2b527d08d2347473f92cc2e1103299bbaa454570c83"


class CandidateQueue(RefinementQueue):
    def __init__(self, project, root):
        super().__init__(project, root)
        self.refinement = project / "outputs/E3_refinement_20261130"
        self.stress_prompts = root / "stress_prompts.csv"

    def copy_previous_score(self, source, arm, seed, digest):
        receipt = json.loads((source / "score_verified.json").read_text())
        if receipt["weights_sha256"] != digest or receipt["rows"] != 300 or receipt.get("mask_passes", 1) != 1:
            raise ValueError(f"Unexpected archived score receipt for {arm}:{seed}.")
        results = rows(source / "metrics.csv")
        if list(map(row_key, results)) != list(map(row_key, rows(self.prompts))):
            raise ValueError(f"Archived prompt coordinates changed for {arm}:{seed}.")
        shutil.copytree(source, self.root / "scores" / arm / str(seed), dirs_exist_ok=True)

    def reuse_previous(self):
        if (self.refinement / "exit.status").read_text().strip() != "0":
            raise ValueError("The continuation reference is incomplete.")
        if file_digest(self.refinement / "val_prompts.csv") != file_digest(self.prompts):
            raise ValueError("The continuation reference uses another prompt version.")
        for native, name in (("baseline", "e3"), ("cosine_neck", "combo")):
            for seed, digest in FROZEN_WEIGHTS[native].items():
                self.copy_previous_score(self.previous / f"scores/{native}/{seed}", name, seed, digest)
        trained = self.refinement / "training/warm_control/42"
        warm42 = trained / "best.pt"
        config = json.loads((trained / "config.json").read_text())
        if (file_digest(warm42) != WARM42_SHA256 or config["init_weights_sha256"] != FROZEN_WEIGHTS["cosine_neck"][42]
                or config["train_samples"] != 700 or config["learning_rate"] != 1e-5
                or len(rows(trained / "history.csv")) != 3 or config.get("mask_passes", 1) != 1):
            raise ValueError("The archived continuation does not match the scheduled control.")
        self.copy_previous_score(self.refinement / "scores/warm_control/42", "continued", 42, WARM42_SHA256)
        target = self.root / "training/continued/42"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "history.csv", "gradient_audit.json", "training_verified.json", "best.pt"):
            shutil.copyfile(trained / name, target / name)
        write_json(target / "reused.json", {"source": str(trained), "weights_sha256": WARM42_SHA256})

    def score_arm(self, arm, seed, weight, *, stress=False):
        if not (self.root / f"scores/{arm}/{seed}/score_verified.json").exists():
            self.score(self.root / "scores" / arm / str(seed), weight, smoke=False)
        if stress:
            self.score(self.root / "stress_scores" / arm / str(seed), weight, smoke=False, manifest=self.stress_prompts)
        print(f"COMPLETED {arm}:{seed}", flush=True)

    def train_arm(self, arm, seed, *, stress=False):
        treatment = ("loose_boxes",) if arm == "loose" else ()
        initial_arm = "baseline" if arm == "e3_continued" else "cosine_neck"
        if arm == "loose" and seed == 42:
            self.warm_train(arm, seed, 1, smoke=True, initial_arm=initial_arm, treatment=treatment)
        weight = self.warm_train(arm, seed, 1, smoke=False, initial_arm=initial_arm, treatment=treatment)
        if arm == "loose":
            config = json.loads((weight.parent / "config.json").read_text())
            if "loose_boxes" not in config:
                raise ValueError("Loose-box training settings are missing from the run receipt.")
        self.score_arm(arm, seed, weight, stress=stress)

    def run(self):
        self.verify_inputs()
        self.check_frozen_weights()
        self.reuse_previous()
        make_stress_prompts(self.dataset, self.stress_prompts)
        write_json(self.root / "failures.json", {})
        for seed in SEEDS[1:]:
            self.train_arm("continued", seed)
        self.score_arm("continued", 42, self.root / "training/continued/42/best.pt", stress=True)
        self.train_arm("loose", 42, stress=True)
        screened = summarize_candidates(self.root, phase="screen")
        write_json(self.root / "screen.json", screened)
        print(f"SCREEN matched_e3={screened['continue_to_control']} loose_repeats={screened['continue_loose']}", flush=True)
        if screened["continue_to_control"]:
            for seed in SEEDS:
                self.train_arm("e3_continued", seed)
        if screened["continue_loose"]:
            for seed in SEEDS[1:]:
                self.score_arm("continued", seed, self.root / f"training/continued/{seed}/best.pt", stress=True)
                self.train_arm("loose", seed, stress=True)
        write_json(self.root / "confirm.json", summarize_candidates(self.root, phase="confirm"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    project, root = args.project.resolve(strict=True), args.run_root.resolve(strict=True)
    os.chdir(root)
    CandidateQueue(project, root).run()


if __name__ == "__main__":
    main()
