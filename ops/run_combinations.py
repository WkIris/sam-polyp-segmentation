"""Run three E3 follow-up experiments and confirm the leading eligible arm."""

import argparse
import json
import os
from pathlib import Path
import shutil

from ops.run_trials import SEEDS, TrialQueue, file_digest, run_module, write_json


COMPONENTS = {
    "cosine_neck": ("cosine", "neck_norm"),
    "low_fill": ("low_fill_weight",),
    "cosine_low_fill": ("cosine", "low_fill_weight"),
}
REFERENCE_SCORES = {
    "baseline": "c90006ad88621d132fcb9210a45e8878af8722a709780f607547549875ce3829",
    "cosine": "7f3102835604502c92749343fb72ceafcbab5b30fb3a9f7db2d0f71cbf6202c0",
    "neck_norm": "4acb7e9e7e6efa02f905a3130a278c5709f250dd1303bc836b80da875853687c",
}
REFERENCE_WEIGHTS = {
    "baseline": "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990",
    "cosine": "f51eefffde2480f47f74529aaa2cd333f9cee6a72084f27cf8d9ffe1a9b6ed9a",
    "neck_norm": "6aceba081332facc6cb55c5a7876c0a935e306f58508777c55c9aaf5dd872496",
}


class CombinationQueue(TrialQueue):
    def reuse_reference(self):
        previous = self.project / "outputs/E3_trials_20261129"
        if (previous / "exit.status").read_text().strip() != "0":
            raise ValueError("The reference queue did not finish successfully.")
        for name in ("val_prompts.csv", "val_groups.csv"):
            if file_digest(self.root / name) != file_digest(previous / name):
                raise ValueError(f"Prior validation protocol differs: {name}")
        if file_digest(self.root / "val_groups.csv") != "ab01cbf65f33830d72e2f8bc54b9b9d68dfa73d717087d4a4e7dae9f83521899":
            raise ValueError("Unexpected validation group manifest.")
        receipts = {}
        for arm, expected in REFERENCE_SCORES.items():
            relative = Path("scores") / arm / "42"
            source = previous / relative
            receipt = json.loads((source / "score_verified.json").read_text())
            weights = self.baseline / "best.pt" if arm == "baseline" else previous / "training" / arm / "42/best.pt"
            actual = file_digest(weights)
            if (file_digest(source / "metrics.csv") != expected or receipt["rows"] != 300
                    or actual != receipt["weights_sha256"] or actual != REFERENCE_WEIGHTS[arm]):
                raise ValueError(f"Reference score did not match the frozen run: {arm}")
            shutil.copytree(source, self.root / relative, dirs_exist_ok=True)
            receipts[arm] = {"metrics_sha256": expected, "weights_sha256": actual}
        write_json(self.root / "reference_scores.json", receipts)

    def analyze(self, phase):
        destination = self.root / f"{phase}.json"
        arguments = ["--run-root", self.root, "--reference-root", self.root, "--val-prompts", self.prompts,
                     "--split-manifest", self.root / "val_groups.csv", "--phase", phase, "--output", destination]
        for failure in sorted(self.failed):
            arguments.extend(["--failed-run", failure])
        run_module("ops.summarize_combinations", arguments, self.root / "analysis.log", self.train_env)
        status = json.loads(destination.read_text(encoding="utf-8"))
        print(f"{phase.upper()} {json.dumps({name: status[name] for name in ('shortlist', 'confirmed', 'winner')})}", flush=True)
        return status

    def run(self, phase):
        self.verify_inputs()
        self.reuse_reference()
        for arm, components in COMPONENTS.items():
            self.run_one(arm, 42, components)
        if phase == "first_pass":
            return
        screened = self.analyze("screen")
        if screened["shortlist"]:
            arm, = screened["shortlist"]
            for seed in SEEDS[1:]:
                self.run_one("baseline", seed)
                self.run_one(arm, seed, COMPONENTS[arm])
        self.analyze("confirm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--phase", choices=("first_pass", "all"), default="all")
    args = parser.parse_args()
    project, run_root = args.project.resolve(strict=True), args.run_root.resolve(strict=True)
    os.chdir(run_root)
    CombinationQueue(project, run_root).run(args.phase)


if __name__ == "__main__":
    main()
