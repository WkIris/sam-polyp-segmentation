"""Publish the three verified seed-42 SAM checkpoints for B's validation."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from ops.package_trials import digest
from ops.summarize_trials import read_csv, row_key


TITLE = "SAM_候选记录与B验证_20261130"
REFINEMENT = "E3_同框自我修正_20261130"
COMBINATIONS = "E3_组合与难图加权_20261129"
REVISION = "6fdee8f2727f4506cfbbe553e23b895e27956588"
BASE_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
METRICS = ("dice", "iou", "boundary_iou")


@dataclass(frozen=True)
class Candidate:
    code: str
    label: str
    status: str
    weight: Path
    scores: Path
    config: Path
    history: Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def candidate_sources(exports, work):
    reflection = exports / REFINEMENT
    combinations = exports / COMBINATIONS
    combo_train = combinations / "training/cosine_neck/42"
    warm_train = reflection / "training/warm_control/42"
    return (
        Candidate("e3_once", "原 E3", "当前默认方案、B 评测参照",
                  reflection / "weights/reference_E3_best.pt", reflection / "scores/e3_once/42",
                  reflection / "reference_config.json", reflection / "reference_history.csv"),
        Candidate("cosine_neck", "余弦 + 颈部归一化", "种子 42 备选，三种子复验未达晋级门槛",
                  work / "combinations_20261129/cloud_artifacts/training/cosine_neck/42/best.pt",
                  combinations / "scores/cosine_neck/42", combo_train / "config.json", combo_train / "history.csv"),
        Candidate("warm_control", "从组合权重再做单遍续训", "种子 42 备选，当前只有一个种子的结果",
                  work / "refinement_20261130/cloud_artifacts/training/warm_control/42/best.pt",
                  reflection / "scores/warm_control/42", warm_train / "config.json", warm_train / "history.csv"),
    )


def stage_payload(stage, exports, candidates):
    reference, combo = exports / REFINEMENT, exports / COMBINATIONS
    for file in ("val_prompts.csv", "val_groups.csv", "SAM-6fdee8f.zip"):
        source = reference / file
        if digest(source) != digest(combo / file):
            raise ValueError(f"Archived references disagree: {file}")
        shutil.copyfile(source, stage / file)
    for name in ("data.py", "evaluate.py", "model.py"):
        (stage / "sam_polyp").mkdir(exist_ok=True)
        shutil.copyfile(reference / "sam_polyp" / name, stage / "sam_polyp" / name)
    (stage / "ops").mkdir()
    for name in ("verify_trials.py", "summarize_trials.py"):
        shutil.copyfile(reference / "ops" / name, stage / "ops" / name)

    (stage / "sources").mkdir()
    shutil.copyfile(combo / "confirm.json", stage / "sources/combinations_confirm.json")
    shutil.copyfile(reference / "confirm.json", stage / "sources/refinement_confirm.json")
    if read_json(reference / "confirm.json")["winner"] != "e3_once" or read_json(combo / "confirm.json")["winner"] != "baseline":
        raise ValueError("The frozen selection records do not support E3 as the default.")
    prompt_hash = digest(stage / "val_prompts.csv")
    rows = read_csv(stage / "val_prompts.csv")
    keys = list(map(row_key, rows))
    if len(keys) != 300 or len(set(keys)) != 300 or {row[2] for row in keys} != {"exact", "jitter"}:
        raise ValueError("Expected the 300 unique fixed validation prompts.")

    record = {}
    for candidate in candidates:
        score_receipt = read_json(candidate.scores / "score_verified.json")
        config = read_json(candidate.config)
        weight_hash = digest(candidate.weight)
        if (score_receipt["weights_sha256"] != weight_hash or score_receipt["rows"] != len(keys)
                or score_receipt.get("mask_passes", 1) != 1):
            raise ValueError(f"Seed-42 one-pass score receipt disagrees: {candidate.code}")
        if (config["seed"] != 42 or config["base_sha256"] != BASE_SHA256 or config["sam_revision"] != REVISION
                or config["validation_prompts_sha256"] != prompt_hash or config.get("mask_passes", 1) != 1):
            raise ValueError(f"Training provenance disagrees: {candidate.code}")
        metrics = candidate.scores / "metrics.csv"
        if list(map(row_key, read_csv(metrics))) != keys:
            raise ValueError(f"Validation rows do not match the fixed box table: {candidate.code}")

        weights = stage / "weights" / f"{candidate.code}.pt"
        weights.parent.mkdir(exist_ok=True)
        shutil.copyfile(candidate.weight, weights)
        settings = stage / "training" / candidate.code
        settings.mkdir(parents=True)
        shutil.copyfile(candidate.config, settings / "config.json")
        shutil.copyfile(candidate.history, settings / "history.csv")
        scores = stage / "scores" / candidate.code / "42"
        scores.mkdir(parents=True)
        for file in ("metrics.csv", "summary.json", "score_verified.json"):
            shutil.copyfile(candidate.scores / file, scores / file)
        shutil.copytree(candidate.scores / "masks", scores / "masks")
        record[candidate.code] = {
            "label": candidate.label, "status": candidate.status, "seed": 42, "mask_passes": 1,
            "weights_sha256": weight_hash, "metrics_sha256": digest(metrics),
            "summary": read_json(scores / "summary.json"),
        }

    write_json(stage / "candidate_manifest.json", {
        "default": "e3_once", "validation_prompts_sha256": prompt_hash,
        "validation_groups_sha256": digest(stage / "val_groups.csv"),
        "base_sha256": BASE_SHA256, "sam_revision": REVISION, "candidates": record,
    })
    return record


def copy_zip(source, destination):
    with zipfile.ZipFile(source) as bundle:
        paths = [PurePosixPath(name) for name in bundle.namelist()]
        if any(path.is_absolute() or ".." in path.parts or '\\' in str(path) or ':' in str(path) for path in paths):
            raise ValueError(f"Invalid relative member in {source}")
        if bundle.testzip() is not None:
            raise ValueError(f"ZIP failed CRC checks: {source}")
        bundle.extractall(destination)


def zip_payload(directory, archive):
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(directory).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        if len(bundle.namelist()) != len(files) or bundle.testzip() is not None:
            raise ValueError(f"ZIP file count or CRC failed: {archive}")
    return files


def verify_extracted(fresh, base, data):
    copy_zip(fresh / "SAM-6fdee8f.zip", fresh / "vendor")
    vendor = fresh / "vendor" / f"segment-anything-{REVISION}"
    if not (vendor / "segment_anything/modeling/sam.py").is_file():
        raise ValueError("The pinned upstream SAM source is missing.")
    env = os.environ | {"PYTHONPATH": str(vendor), "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUTF8": "1"}

    def run(args):
        proc = subprocess.run([sys.executable, "-B", *args], cwd=fresh, env=env,
                              text=True, encoding="utf-8", check=True, capture_output=True)
        return proc.stdout

    environment = json.loads(run(["-c", "import json, torch; assert torch.cuda.is_available(); "
        "print(json.dumps({'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__, 'cuda':torch.version.cuda}))"]))
    archived = json.loads(run(["-c", "import json, sys; from pathlib import Path; from ops.verify_trials import verify; "
        "print(json.dumps(verify(Path('.'), Path(sys.argv[1]), expected_arms=('cosine_neck','warm_control'), "
        "baseline_arm='e3_once')))", str(data)]))
    checks = {}
    manifest = read_json(fresh / "candidate_manifest.json")
    for arm, item in manifest["candidates"].items():
        destination = fresh / "reproduced" / arm
        weights = fresh / "weights" / f"{arm}.pt"
        scored = fresh / "scores" / arm / "42" / "metrics.csv"
        if digest(weights) != item["weights_sha256"] or digest(scored) != item["metrics_sha256"]:
            raise ValueError(f"Extracted candidate bytes differ: {arm}")
        try:
            run(["-m", "sam_polyp.evaluate", "score", "--base", str(base), "--weights", str(weights),
                 "--data-root", str(data), "--manifest", "val_prompts.csv", "--output", str(destination),
                 "--device", "cuda", "--precision", "fp32", "--mask-passes", "1",
                 "--boundary-iou", "--save-masks", "--limit", "2"])
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Fresh model inference failed for {arm}: {error.stderr}") from error
        old, replayed = read_csv(scored)[:2], read_csv(destination / "metrics.csv")
        score_fields = (*METRICS, "fp_pixels", "fn_pixels")
        expected_ids = list(map(row_key, old))
        if len(replayed) != 2 or list(map(row_key, replayed)) != expected_ids:
            raise ValueError(f"Fresh candidate did not reproduce both frozen prompts: {arm}")
        def row_evidence(rows):
            return [[int(index), row_key(row), row["mask_sha256"], *[float(row[name]) for name in score_fields]]
                    for index, row in enumerate(rows)]

        expected, actual = row_evidence(old), row_evidence(replayed)
        if expected != actual:
            raise ValueError(f"Fresh candidate differs in mask or metric values: {arm}")
        checks[arm] = {
            "rows": len(replayed), "image_id": old[0]["image_id"],
            "verified_mask_hashes": {row["condition"]: row["mask_sha256"] for row in replayed},
            "matching_score_fields": list(score_fields),
            "reproduced_rows_sha256": hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
        }
    return {"device": environment, "archived_mask_checks": archived, "fresh_reload_checks": checks}


def score_table(record):
    rows = ["| 权重 | 粗框 Dice | 粗框 IoU | 粗框边界 IoU | 当前用途 |", "| --- | ---: | ---: | ---: | --- |"]
    for item in record.values():
        scores = item["summary"]["jitter"]
        values = [f"{scores[key] * 100:.2f}%" for key in METRICS]
        rows.append("| " + " | ".join((item["label"], *values, item["status"])) + " |")
    return "\n".join(rows)


def readme(record):
    return f"""# SAM 息肉分割候选与 B 验证

当前默认方案是 **原 E3 单遍**。另两份权重和默认方案一起交 B 做验证。三份均为种子 42，使用相同的 150 张 Kvasir 验证图、同一套框、FP32 与原尺寸掩码评测。

{score_table(record)}

组合方案的三个种子平均提高 0.25 个百分点，95% 区间跨过零。单遍续训备选只有种子 42 的结果。B 先把三份作为同一协议下的验证对照，之后再与 A 决定谁进入正式测试。

## 先验证能复跑

在解压目录打开 PowerShell。准备可运行 CUDA 的 PyTorch 与配套 TorchVision、NumPy、Pillow、原有 Kvasir 数据目录，以及单独提供的官方 SAM ViT-B 权重 `sam_vit_b_01ec64.pth`，其 SHA-256 为 `{BASE_SHA256}`。[官方权重来源](https://github.com/facebookresearch/segment-anything)

```powershell
python -m zipfile -e SAM-6fdee8f.zip vendor
$env:PYTHONPATH = (Resolve-Path 'vendor/segment-anything-{REVISION}').Path
$env:NVIDIA_TF32_OVERRIDE = '0'
$base = '../sam_vit_b_01ec64.pth'
$kvasir = 'D:\\数据\\sam_polyp'
python -m sam_polyp.evaluate score --base $base --weights weights/e3_once.pt --data-root $kvasir --manifest val_prompts.csv --output B_results/check --precision fp32 --mask-passes 1 --limit 2 --boundary-iou --save-masks
```

这条命令复跑同一张图的两个固定框。对应记录在 `scores/e3_once/42/metrics.csv` 前两行。`local_verification.json` 保存三份权重在本地 RTX 4060 实际复跑的掩码校验值和逐行分数校验结果。

## B 跑自然图像验证

让三份权重共用 B 已固定的 COCO 自然图像验证集、实例掩码和提示表。提示表列为 `image_id,instance_id,condition,image_path,mask_path,x0,y0,x1,y1`，图像和掩码路径相对 `$coco`。以下命令仍采用单遍和 FP32。

```powershell
$coco = 'D:\\数据\\COCO'
$manifest = 'D:\\数据\\coco_val_prompts.csv'
Get-FileHash $manifest -Algorithm SHA256
foreach ($candidate in 'e3_once', 'cosine_neck', 'warm_control') {{
    python -m sam_polyp.evaluate score --base $base --weights "weights/$candidate.pt" --data-root $coco --manifest $manifest --output "B_results/COCO/$candidate" --precision fp32 --mask-passes 1 --save-masks
    if ($LASTEXITCODE -ne 0) {{ throw "$candidate 评测失败" }}
}}
```

粗框平均 IoU 是这一轮通用验证的主指标。备选相对原 E3 的降幅最多 0.50 个百分点。回传同一份 COCO 提示表的校验值、三组 `metrics.csv` 与 `summary.json`，再共同决定正式测哪份权重。验证成绩以 B 实跑为准。

包内的 `val_prompts.csv`、`val_groups.csv`、三组 `scores/` 和 `training/` 对应本项目的固定息肉验证。`candidate_manifest.json` 记录选模状态及文件校验值。`SHA256SUMS.txt` 用于核对压缩包内容。两遍自我修正另见《E3 同框自我修正》归档。
"""


def publish(exports, work, base, data):
    target = exports / TITLE
    archive = exports / f"{TITLE}.zip"
    note = exports / f"{TITLE}.md"
    if any(path.exists() for path in (target, archive, note)):
        raise FileExistsError(f"The candidate handoff already exists: {target}")
    if digest(base) != BASE_SHA256:
        raise ValueError("The companion SAM ViT-B weights do not match the verified base hash.")
    with TemporaryDirectory(prefix=".candidate-staging-", dir=exports) as tempdir:
        temporary = Path(tempdir)
        payload = temporary / "payload"
        payload.mkdir()
        record = stage_payload(payload, exports, candidate_sources(exports, work))
        write_json(payload / "failures.json", {})
        (payload / "README.md").write_text(readme(record), encoding="utf-8")
        preliminary = temporary / "verification.zip"
        zip_payload(payload, preliminary)
        fresh = temporary / "fresh"
        copy_zip(preliminary, fresh)
        verified = verify_extracted(fresh, base, data)
        write_json(payload / "local_verification.json", verified)
        checksums = {p.relative_to(payload).as_posix(): digest(p)
                     for p in sorted(payload.rglob("*")) if p.is_file()}
        (payload / "SHA256SUMS.txt").write_text("".join(f"{sha}  {path}\n" for path, sha in checksums.items()), encoding="utf-8")
        finished = temporary / "handoff.zip"
        contents = zip_payload(payload, finished)
        with zipfile.ZipFile(finished) as bundle:
            if set(bundle.namelist()) != {*checksums, "SHA256SUMS.txt"}:
                raise ValueError("Final ZIP contents disagree with the checksum manifest.")
            for name, expected in checksums.items():
                with bundle.open(name) as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                        raise ValueError(f"Final ZIP content hash mismatch: {name}")

        note_text = f"""# SAM 候选记录与 B 验证

**原 E3 单遍仍是默认方案。** 另两份单遍权重已经备好，交 B 用同一批 COCO 验证图比较。

{score_table(record)}

上表为种子 42 在 Kvasir-SEG 的 150 张固定验证图上的结果。每份权重都从压缩包新解压后，用本地 RTX 4060 复跑同一张图的贴合框和粗框。六个预测的掩码和逐项分数都与归档一致。900 条历史验证记录及对应掩码也已核对。正式测试集仍留待定版后评测。

- [下载交接 ZIP]({TITLE}.zip)
- [B 的复跑和 COCO 验证命令]({TITLE}/README.md)
- [校验记录]({TITLE}/local_verification.json)
- [两遍自我修正归档]({REFINEMENT}.md)

ZIP SHA-256 为 `{digest(finished)}`。
"""
        (temporary / "note.md").write_text(note_text, encoding="utf-8")
        payload.rename(target)
        finished.rename(archive)
        (temporary / "note.md").rename(note)
    return {"zip": str(archive), "sha256": digest(archive), "bytes": archive.stat().st_size,
            "entries": len(contents), "verification": verified}


def main():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=workspace / "exports/sam_vit_b_01ec64.pth")
    parser.add_argument("--data-root", type=Path, default=workspace / ".sam-work/local_eval_data")
    args = parser.parse_args()
    result = publish(workspace / "exports", workspace / ".sam-work", args.base.resolve(), args.data_root.resolve())
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
