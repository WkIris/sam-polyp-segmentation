"""Create a companion ZIP only after the loose-box candidate qualifies."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from ops.package_candidates import BASE_SHA256, REVISION, TITLE as HANDOFF_TITLE
from ops.package_candidates import copy_zip, digest, read_json, write_json, zip_payload
from ops.summarize_candidates import STRESS_CONDITIONS, read_verified_score, stress_protocol, summarize_candidates
from ops.summarize_trials import METRICS, SEEDS, read_csv, read_protocol, row_key


TITLE = "SAM_松框候选补充包_20261130"
SEALED_SHA256 = "9f54a7eb143d8af0355f78538c22cbe6bc4df12abba21b5155640dc457f199b6"
QUALIFIED = {"all_conditions", "pressure_only"}


def qualifications(confirm):
    if confirm["phase"] != "confirm":
        raise ValueError("The package requires confirm-phase results.")
    stress = confirm["stress"]
    classification = stress["classification"]
    if classification not in QUALIFIED:
        return classification
    proof = stress["confirmation"]
    if proof["status"] != "passes" or set(proof["seed_scores"]) != {str(seed) for seed in SEEDS}:
        raise ValueError("A qualified loose-box candidate requires three confirmed seeds.")
    return classification


def stage_inputs(root, output, confirm, sealed_manifest):
    for key in ("val_prompts", "val_groups", "stress_prompts"):
        source = root / f"{key}.csv"
        sha256 = digest(source)
        if sha256 != confirm["receipts"][key]["sha256"]:
            raise ValueError(f"Prompt or group file changed after confirmation: {key}")
        if key.startswith("val_") and sha256 != sealed_manifest[f"validation_{key[4:]}_sha256"]:
            raise ValueError(f"Validation protocol differs from the sealed handoff: {key}")
        shutil.copyfile(source, output / source.name)
    canonical = read_protocol(root / "val_prompts.csv", root / "val_groups.csv")
    pressure = stress_protocol(root / "stress_prompts.csv", canonical)
    canonical_arms = ("e3", "combo", "continued", "loose")
    if confirm["controls"]["continued"]["matched_control_available"]:
        canonical_arms += ("e3_continued",)
    for directory, arms, protocol in (("scores", canonical_arms, canonical),
                                      ("stress_scores", ("continued", "loose"), pressure)):
        for arm in arms:
            for seed in SEEDS:
                _, proof = read_verified_score(root, directory, arm, seed, protocol)
                if proof != confirm["receipts"][directory][arm][str(seed)]:
                    raise ValueError(f"Score receipt changed after confirmation: {directory}/{arm}/{seed}")
                source = root / directory / arm / str(seed)
                destination = output / directory / arm / str(seed)
                destination.mkdir(parents=True)
                for file in ("metrics.csv", "summary.json", "score_verified.json"):
                    shutil.copyfile(source / file, destination / file)

    for arm in ("continued", "loose"):
        for seed in SEEDS:
            source = root / "training" / arm / str(seed)
            destination = output / "training" / arm / str(seed)
            config = read_json(source / "config.json")
            receipt = read_json(source / "training_verified.json")
            if (config["seed"] != seed or config["sam_revision"] != REVISION or config["base_sha256"] != BASE_SHA256
                    or config["validation_prompts_sha256"] != confirm["receipts"]["val_prompts"]["sha256"]
                    or config["train_samples"] != 700 or config["experiment"] != "E3"
                    or config["model_variant"] != "neck_norm" or config["learning_rate"] != 1e-5
                    or config.get("mask_passes", 1) != 1 or (arm == "loose") != ("loose_boxes" in config)
                    or receipt["epochs"] != 3 or receipt["seed"] != seed or receipt.get("mask_passes", 1) != 1):
                raise ValueError(f"Training provenance does not match the planned intervention: {arm}:{seed}")
            destination.mkdir(parents=True)
            for name in ("config.json", "history.csv", "training_verified.json"):
                shutil.copyfile(source / name, destination / name)

    weight = root / "training/loose/42/best.pt"
    weight_digest = digest(weight)
    for directory in ("scores", "stress_scores"):
        receipt = read_json(output / directory / "loose/42/score_verified.json")
        if weight_digest != receipt["weights_sha256"]:
            raise ValueError(f"Loose seed-42 weight does not match the verified {directory} checkpoint.")
    (output / "weights").mkdir()
    shutil.copyfile(weight, output / "weights/loose_seed42.pt")
    shutil.copyfile(root / "confirm.json", output / "confirm.json")
    return weight_digest


def verify_sample(fresh, sealed, base, data):
    # Reproduce with the exact loader B already has, in a fresh extraction.
    with zipfile.ZipFile(sealed) as archive:
        for name in ("sam_polyp/data.py", "sam_polyp/evaluate.py", "sam_polyp/model.py", "SAM-6fdee8f.zip"):
            archive.extract(name, fresh)
    copy_zip(fresh / "SAM-6fdee8f.zip", fresh / "vendor")
    vendor = fresh / "vendor" / f"segment-anything-{REVISION}"
    env = os.environ | {"PYTHONPATH": str(vendor), "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUTF8": "1"}

    ordinary = read_csv(fresh / "val_prompts.csv")
    stress = read_csv(fresh / "stress_prompts.csv")
    sample = ordinary[0]["image_id"]
    selected = [r for r in ordinary if r["image_id"] == sample]
    selected.extend(r for r in stress if r["image_id"] == sample and r["condition"] in STRESS_CONDITIONS)
    if len(selected) != 4 or {r["condition"] for r in selected} != {"exact", "jitter", *STRESS_CONDITIONS}:
        raise ValueError("Expected four prompt conditions for the frozen replay image.")
    with (fresh / "smoke_prompts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    command = [sys.executable, "-B", "-m", "sam_polyp.evaluate", "score", "--base", str(base),
               "--weights", "weights/loose_seed42.pt", "--data-root", str(data), "--manifest", "smoke_prompts.csv",
               "--output", "reproduced", "--device", "cuda", "--precision", "fp32", "--mask-passes", "1",
               "--boundary-iou", "--save-masks"]
    proc = subprocess.run(command, cwd=fresh, env=env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Clean-directory one-pass replay failed: {proc.stderr}")
    expected = {row_key(row): row for source in ("scores", "stress_scores")
                for row in read_csv(fresh / source / "loose/42/metrics.csv")}
    actual = read_csv(fresh / "reproduced/metrics.csv")
    if list(map(row_key, actual)) != list(map(row_key, selected)):
        raise ValueError("Replayed samples differ from the planned geometry.")
    comparators = (*METRICS, "fp_pixels", "fn_pixels")
    for row in actual:
        old = expected[row_key(row)]
        if (row["mask_sha256"] != old["mask_sha256"]
                or any(float(row[field]) != float(old[field]) for field in comparators)):
            raise ValueError(f"Replayed mask or scores differ for {row['condition']}.")
    return {"image_id": sample, "rows": len(actual), "matching_score_fields": list(comparators),
            "mask_sha256": {row["condition"]: row["mask_sha256"] for row in actual},
            "reproduced_metrics_sha256": digest(fresh / "reproduced/metrics.csv")}


def readme(classification, confirm, sha256):
    status = ("常规和压力验证均达到本轮门槛，可交 B 做通用验证。" if classification == "all_conditions"
              else "只达到松框压力验证门槛，作为压力情景的对照。")
    proof = confirm["stress"]["confirmation"]
    numbers = proof["mean_changes_pp"]
    return f"""# SAM 松框候选补充包

**{status}** 当前正式默认仍是原 E3，待 A、B 完成同协议自然图像验证后决定后续方案。

分数来自 150 张固定验证图上三个种子的同种子对照。相对普通续训模型，15% 与 30% 松框的平均粗框 Dice 变化为 {numbers['pressure_dice']:+.2f} 个百分点。贴合框与常规粗框变化分别为 {numbers['exact_dice']:+.2f}、{numbers['jitter_dice']:+.2f} 个百分点。`confirm.json` 保留全部判定依据。

`weights/loose_seed42.pt` 是通过实际复跑的种子 42 权重，SHA-256 为 `{sha256}`。`training/`、`scores/` 和 `stress_scores/` 保存三个种子的设置、轮次和逐图评分。评分表包含归档掩码校验值。`local_verification.json` 保存新解压后在固定验证图上复跑四种框的结果。

## 使用原交接包的评测入口

从原交接包《{HANDOFF_TITLE}》的解压目录运行 PowerShell。先按它的 README 解压固定版 SAM，并准备同一份官方 ViT-B 原版权重。将下面的路径换成实际目录。

```powershell
$env:PYTHONPATH = (Resolve-Path 'vendor/segment-anything-{REVISION}').Path
$env:NVIDIA_TF32_OVERRIDE = '0'
$extra = 'D:\\松框补充包的解压目录'
$base = '../sam_vit_b_01ec64.pth'
$dataset = 'D:\\数据\\sam_polyp'
foreach ($manifest in 'val_prompts.csv', 'stress_prompts.csv') {{
    python -m sam_polyp.evaluate score --base $base --weights "$extra/weights/loose_seed42.pt" --data-root $dataset --manifest "$extra/$manifest" --output "B_results/loose/$manifest" --precision fp32 --mask-passes 1 --boundary-iou --save-masks
    if ($LASTEXITCODE -ne 0) {{ throw "$manifest 评测失败" }}
}}
```

B 在固定自然图像验证中沿用同一单遍入口，将数据目录和提示文件切换为同协议的 COCO 清单。正式测试由双方锁定方案后再运行。
"""


def publish(run_root, exports, base, data):
    confirm = read_json(run_root / "confirm.json")
    classification = qualifications(confirm)
    if classification not in QUALIFIED:
        return {"classification": classification, "zip": None}
    recalculated = summarize_candidates(run_root, phase="confirm")
    if (qualifications(recalculated) != classification or recalculated["validation"] != confirm["validation"]
            or recalculated["receipts"] != confirm["receipts"] or recalculated["controls"] != confirm["controls"]):
        raise ValueError("The confirmation cannot be reproduced from the downloaded scores.")
    output = exports / f"{TITLE}.zip"
    if output.exists():
        raise FileExistsError(output)
    sealed = exports / f"{HANDOFF_TITLE}.zip"
    if digest(sealed) != SEALED_SHA256 or digest(base) != BASE_SHA256:
        raise ValueError("The sealed B handoff or the original SAM weights differ from the verified copy.")
    with zipfile.ZipFile(sealed) as archive:
        manifest = json.loads(archive.read("candidate_manifest.json"))

    with TemporaryDirectory(prefix=".loose-package-", dir=exports) as temporary:
        temporary = Path(temporary)
        stage = temporary / "payload"
        stage.mkdir()
        weight_sha256 = stage_inputs(run_root, stage, confirm, manifest)
        (stage / "README.md").write_text(readme(classification, recalculated, weight_sha256), encoding="utf-8")
        preflight = temporary / "preflight.zip"
        zip_payload(stage, preflight)
        fresh = temporary / "fresh"
        copy_zip(preflight, fresh)
        verified = verify_sample(fresh, sealed, base, data)
        verified.update(sealed_handoff_sha256=SEALED_SHA256, weights_sha256=weight_sha256)
        write_json(stage / "local_verification.json", verified)
        hashes = {file.relative_to(stage).as_posix(): digest(file)
                  for file in sorted(stage.rglob("*")) if file.is_file()}
        (stage / "SHA256SUMS.txt").write_text("".join(f"{sha}  {name}\n" for name, sha in hashes.items()), encoding="utf-8")
        packaged = temporary / "handoff.zip"
        files = zip_payload(stage, packaged)
        with zipfile.ZipFile(packaged) as bundle:
            for name, wanted in hashes.items():
                with bundle.open(name) as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != wanted:
                        raise ValueError(f"Final ZIP content hash mismatch: {name}")
        if digest(sealed) != SEALED_SHA256:
            raise ValueError("The companion handoff has changed during packaging.")
        packaged.rename(output)
    return {"classification": classification, "zip": str(output), "sha256": digest(output),
            "bytes": output.stat().st_size, "entries": len(files), "verification": verified}


def main():
    work = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=work / "exports/sam_vit_b_01ec64.pth")
    parser.add_argument("--data-root", type=Path, default=work / ".sam-work/local_eval_data")
    args = parser.parse_args()
    result = publish(args.run_root.resolve(), work / "exports", args.base.resolve(), args.data_root.resolve())
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
