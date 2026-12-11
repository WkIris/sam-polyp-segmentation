"""Verify downloaded experiment evidence and archive the validation handoff."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from ops.package_candidates import BASE_SHA256, REVISION, copy_zip, digest, write_json, zip_payload
from ops.report_zoom_pair import build_report
from ops.summarize_trials import METRICS, SEEDS, read_csv, row_key
from ops.summarize_zoom_pair import summarize_zoom_pair
from ops.verify_trials import verify


ARMS = ("pair_control", "pair_consistency", "crop")
TITLE = "E3_双框与局部放大_20261130"
ARCHIVE_TOOLS = (
    "diagnose_zoom_pair", "report_zoom_pair", "report_trials", "run_zoom_pair", "run_refinement", "run_trials",
    "summarize_zoom_pair", "summarize_refinement", "summarize_combinations", "summarize_candidates",
    "summarize_trials", "verify_trials",
)


def same_summary(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_summary(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same_summary(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-10)
    return left == right


def verify_selection(root):
    result = {}
    for phase, name in (("screen", "screen.json"), ("confirm", "final.json")):
        if (root / name).is_file():
            result[phase] = summarize_zoom_pair(root, phase=phase)
            if not same_summary(json.loads((root / name).read_text(encoding="utf-8")), result[phase]):
                raise ValueError(f"Downloaded score tables disagree with {name}.")
    if "screen" not in result:
        raise ValueError("The experiment has no validated screening result.")
    return result


def confirmed_methods(result):
    return {arm: [track for track, item in decisions.items()
                  if item["status"] == "passes" and tuple(item["seeds"]) == SEEDS]
            for arm, decisions in result.get("decision", {}).items()}


def check_new_weights(root):
    hashes = {}
    counts = json.loads((root / "local_geometry_audit.json").read_text(encoding="utf-8"))["details"]
    for arm in ARMS:
        for folder in sorted((root / "training" / arm).glob("*")):
            weight = folder / "best.pt"
            if not weight.is_file():
                raise ValueError(f"Downloaded training has no best checkpoint: {folder}")
            weight_hash = digest(weight)
            trees = ("scores", "stress_scores") if arm != "crop" else ("scores",)
            for tree in trees:
                proof = json.loads((root / tree / arm / folder.name / "score_verified.json").read_text())
                if proof["weights_sha256"] != weight_hash or proof["rows"] != 300:
                    raise ValueError(f"Checkpoint and verified score disagree: {tree}/{arm}/{folder.name}")
            if folder.name == "42":
                kind = "cropped" if arm == "crop" else "paired"
                history = read_csv(folder / "history.csv")
                if any(int(row[kind + "_samples"]) != counts[row["epoch"]][kind] for row in history):
                    raise ValueError(f"Training interventions disagree with the independent geometry audit: {arm}.")
            hashes[f"{arm}/{folder.name}"] = weight_hash
    for arm in ("pair_consistency", "crop"):
        smoke = root / "smoke" / arm / "42"
        first = json.loads((smoke / "first_epoch.json").read_text())
        resumed = json.loads((smoke / "resume_verified.json").read_text())
        if first["epoch"] != 1 or resumed["epochs"] != [1, 2] or first["last_sha256"] == resumed["second_sha256"]:
            raise ValueError(f"Could not confirm resumed smoke training: {arm}.")
    return hashes


def replay(root, fresh, base, dataset):
    copy_zip(fresh / "SAM-6fdee8f.zip", fresh / "vendor")
    vendor = fresh / "vendor" / f"segment-anything-{REVISION}"
    env = os.environ | {"PYTHONPATH": str(vendor), "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUTF8": "1"}
    replay_checks = {}
    for arm in ARMS:
        metric_dirs = ["scores"] if arm == "crop" else ["scores", "stress_scores"]
        manifests = ["val_prompts.csv"] if arm == "crop" else ["val_prompts.csv", "stress_prompts.csv"]
        sample = read_csv(root / "val_prompts.csv")[0]["image_id"]
        examples = [row for filename in manifests for row in read_csv(root / filename) if row["image_id"] == sample]
        fixture = fresh / f"{arm}_prompts.csv"
        with fixture.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(examples[0]))
            writer.writeheader()
            writer.writerows(examples)
        baseline = {row_key(row): row for directory in metric_dirs
                    for row in read_csv(root / directory / arm / "42/metrics.csv")}
        replay_results = fresh / "replayed" / arm
        weight = fresh / "weights" / f"{arm}_42.pt"
        if not weight.is_file():
            weight = root / "training" / arm / "42/best.pt"
        proc = subprocess.run([sys.executable, "-B", "-m", "sam_polyp.evaluate", "score", "--base", str(base),
                               "--weights", str(weight), "--data-root", str(dataset),
                               "--manifest", str(fixture), "--output", str(replay_results), "--device", "cuda",
                               "--precision", "fp32", "--mask-passes", "1", "--boundary-iou", "--save-masks"],
                              cwd=fresh, env=env, capture_output=True, text=True, encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(f"Fresh replay failed for {arm}: {proc.stderr}")
        predictions = read_csv(replay_results / "metrics.csv")
        if list(map(row_key, predictions)) != list(map(row_key, examples)):
            raise ValueError(f"Replayed prompt coordinates changed for {arm}.")
        for row in predictions:
            expected = baseline[row_key(row)]
            if row["mask_sha256"] != expected["mask_sha256"] or any(
                    float(row[key]) != float(expected[key]) for key in (*METRICS, "fp_pixels", "fn_pixels")):
                raise ValueError(f"Replayed mask or metrics changed for {arm}:{row['condition']}.")
        replay_checks[arm] = {"image_id": sample, "rows": len(predictions),
                              "mask_sha256": {row["condition"]: row["mask_sha256"] for row in predictions}}
    return replay_checks


def copy_evidence(root, stage):
    for file in sorted(root.iterdir()):
        if file.is_file() and file.suffix in {".csv", ".json", ".log", ".txt", ".jpg", ".md", ".status"}:
            shutil.copyfile(file, stage / file.name)
    for directory in ("scores", "stress_scores", "training", "smoke"):
        for file in sorted((root / directory).rglob("*")):
            if file.is_file() and file.suffix in {".csv", ".json", ".log", ".txt"}:
                dest = stage / file.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)


def check_source(root, source):
    hashes = {}
    for line in (root / "deployment_sha256.txt").read_text(encoding="ascii").splitlines():
        expected, name = line.split(maxsplit=1)
        if name.startswith("src/"):
            relative = Path(name.removeprefix("src/"))
            if relative.is_absolute() or ".." in relative.parts or digest(source / relative) != expected:
                raise ValueError(f"Local source differs from the version used in training: {name}.")
            hashes[relative.as_posix()] = expected
    for required in ("sam_polyp/train.py", "sam_polyp/data.py", "ops/summarize_zoom_pair.py"):
        if required not in hashes:
            raise ValueError(f"Missing cloud deployment receipt for {required}.")
    return hashes


def write_handoff(stage, qualified):
    if not qualified:
        return
    arms = ", ".join(f"'{arm}'" for arm in qualified)
    note = f"""# B 的同协议验证

以下候选通过固定息肉验证。和原 E3 用同一批 COCO 图、同一份提示表，再决定是否进入正式测试。

在解压目录使用带 CUDA 的 PyTorch 与配套 TorchVision，单独准备官方 ViT-B 权重。

```powershell
python -m zipfile -e SAM-6fdee8f.zip vendor
$env:PYTHONPATH = (Resolve-Path 'vendor/segment-anything-{REVISION}').Path
$env:NVIDIA_TF32_OVERRIDE = '0'
$base = 'D:\\SAM项目\\sam_vit_b_01ec64.pth'
$data = 'D:\\SAM项目\\COCO'
$manifest = 'D:\\SAM项目\\coco_val_prompts.csv'
Get-FileHash $manifest -Algorithm SHA256
foreach ($arm in @({arms})) {{
    python -B -m sam_polyp.evaluate score --base $base --weights "weights/${{arm}}_42.pt" --data-root $data --manifest $manifest --output "B_results/$arm" --precision fp32 --mask-passes 1 --save-masks
    if ($LASTEXITCODE -ne 0) {{ throw "评测失败 $arm" }}
}}
```

回复同一份提示表的校验值、各组 `metrics.csv` 和 `summary.json`。主评测看粗框平均 IoU，备选相对原 E3 最多降 0.50 个百分点。已交付的原 E3 仍作参照。双方锁定模型再跑正式测试。
"""
    (stage / "B_同协议验证.md").write_text(note, encoding="utf-8")


def publish(root, exports, base, dataset, source):
    result = verify_selection(root)
    qualified = {arm: paths for arm, paths in confirmed_methods(result.get("confirm", {})).items() if paths}
    hashes = check_new_weights(root)
    mask_checks = verify(root, dataset, expected_arms=ARMS, baseline_arm="e3", include_stress=True)
    target, archive = exports / TITLE, exports / f"{TITLE}.zip"
    if target.exists() or archive.exists():
        raise FileExistsError(f"The experiment archive already exists: {target}")
    if digest(base) != BASE_SHA256:
        raise ValueError("Incorrect base weight for clean replay.")
    source_hashes = check_source(root, source)
    with TemporaryDirectory(prefix=".zoom-pair-", dir=exports) as name:
        temporary = Path(name)
        stage = temporary / "evidence"
        stage.mkdir()
        copy_evidence(root, stage)
        shutil.copytree(source / "sam_polyp", stage / "sam_polyp",
                        ignore=shutil.ignore_patterns("__pycache__", "test_*.py"))
        (stage / "ops").mkdir()
        for name in ARCHIVE_TOOLS:
            source_file = source / "ops" / f"{name}.py"
            shutil.copyfile(source_file, stage / "ops" / source_file.name)
        prior = exports / "SAM_候选记录与B验证_20261130/SAM-6fdee8f.zip"
        shutil.copyfile(prior, stage / prior.name)
        for arm in qualified:
            for seed in SEEDS:
                weight = stage / "weights" / f"{arm}_{seed}.pt"
                weight.parent.mkdir(exist_ok=True)
                shutil.copyfile(root / "training" / arm / str(seed) / "best.pt", weight)
                if digest(weight) != hashes[f"{arm}/{seed}"]:
                    raise ValueError(f"Staged weight did not match the checked checkpoint: {arm}:{seed}.")

        starter = temporary / "preflight.zip"
        zip_payload(stage, starter)
        fresh = temporary / "fresh"
        copy_zip(starter, fresh)
        proof = {"qualified": qualified, "weights_sha256": hashes, "source_sha256": source_hashes,
                 "archived_mask_checks": mask_checks,
                 "fresh_replay": replay(root, fresh, base, dataset),
                 "mask_total": sum(item["masks"] for item in mask_checks.values())}
        write_json(stage / "local_verification.json", proof)
        panel = stage / "zoom_pair_diagnostics.jpg"
        build_report(stage, stage / "README.md", panel=panel if panel.is_file() else None)
        write_handoff(stage, qualified)
        receipts = sorted(file for file in stage.rglob("*") if file.is_file())
        (stage / "SHA256SUMS.txt").write_text("".join(f"{digest(file)}  {file.relative_to(stage).as_posix()}\n"
                                                       for file in receipts), encoding="utf-8")
        ready = temporary / "evidence.zip"
        zip_payload(stage, ready)
        ready.rename(archive)
        stage.rename(target)
    return {"archive": str(archive), "report": str(target / "README.md"), "sha256": digest(archive), **proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "exports", "base", "dataset", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(*(getattr(args, name).resolve(strict=True)
                               for name in ("run_root", "exports", "base", "dataset", "source"))), indent=2))


if __name__ == "__main__":
    main()
