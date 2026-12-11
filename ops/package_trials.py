"""Build a reproducible local handoff from the checked cloud trial artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def winner_record(run):
    source = run / "combo.json"
    if not source.exists():
        source = run / "confirm.json"
    return json.loads(source.read_text(encoding="utf-8"))


def handoff(target, run, report, source_zip, vendor_zip, verification, *,
            title="E3 顶会优化对照交接", report_module="report_trials.py", baseline_arm="baseline"):
    selection = winner_record(run)
    winner = selection["winner"]
    winning_weights = run / ("reference_E3_best.pt" if winner == baseline_arm else f"training/{winner}/42/best.pt")
    winning_hash = digest(winning_weights)
    score_receipt = json.loads((run / f"scores/{winner}/42/score_verified.json").read_text(encoding="utf-8"))
    if score_receipt["weights_sha256"] != winning_hash:
        raise ValueError("Winner weights do not match the scored checkpoint.")
    pass_option = " --mask-passes 2" if score_receipt.get("mask_passes", 1) == 2 else ""
    target.mkdir()
    (target / "weights").mkdir()
    shutil.copyfile(winning_weights, target / "weights/selected_seed42.pt")
    shutil.copyfile(run / "reference_E3_best.pt", target / "weights/reference_E3_best.pt")
    shutil.copyfile(vendor_zip, target / "SAM-6fdee8f.zip")
    shutil.copyfile(verification, target / "local_verification.json")
    shutil.copyfile(report / "report.md", target / "实验结果.md")
    if (report / "failure_comparison.jpg").is_file():
        shutil.copyfile(report / "failure_comparison.jpg", target / "failure_comparison.jpg")
    with zipfile.ZipFile(source_zip) as source:
        if source.testzip() is not None:
            raise ValueError("Corrupt source ZIP.")
        source.extractall(target)
    for helper in ("report_trials.py", report_module, "verify_trials.py"):
        if (target / "ops" / helper).is_file():
            continue
        shutil.copyfile(Path(__file__).with_name(helper), target / "ops" / helper)
    for name in ("val_prompts.csv", "val_groups.csv", "screen.json", "confirm.json", "combo.json", "warm_screen.json", "warm_confirm.json",
                 "failures.json", "input_hashes.json", "environment.txt", "reference_history.csv",
                 "reference_config.json", "reference_scores.json", "analysis.log", "queue.log"):
        if (run / name).is_file():
            shutil.copyfile(run / name, target / name)
    shutil.copytree(run / "scores", target / "scores")
    for tree in ("training", "smoke"):
        if (run / tree).is_dir():
            shutil.copytree(run / tree, target / tree, ignore=shutil.ignore_patterns("*.pt"))
    (target / "README.md").write_text(f"""# {title}

[实验结果](实验结果.md)记录各组结果、筛选和复查。Kvasir 验证选中的方案是 `{winner}`，交付种子 42 的最佳权重。若选中原 E3，两份权重相同，便于沿用同一条比较命令。

`scores/` 保存每次评测的逐图结果和原尺寸预测 PNG。`training/` 保存训练设置、每轮日志和参数检查。`screen.json`、`confirm.json` 和有组合时的 `combo.json` 保存原始筛选依据。完整续训状态仍保存在云端实验目录。

## 复现息肉验证

准备 PyTorch、NumPy、Pillow、项目现有 Kvasir 数据目录，以及官方 SAM ViT-B 原版权重 `sam_vit_b_01ec64.pth`。原版权重单独提供，也可从 [SAM 官方仓库](https://github.com/facebookresearch/segment-anything) 获取。SHA-256 为 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`。

```bash
python -m zipfile -e SAM-6fdee8f.zip vendor
python -m pip install ./vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588
export NVIDIA_TF32_OVERRIDE=0
python -m sam_polyp.evaluate score --base /path/sam_vit_b_01ec64.pth --weights weights/selected_seed42.pt --data-root /path/Kvasir --manifest val_prompts.csv --output reproduced --precision fp32 --boundary-iou --save-masks{pass_option}
```

复跑原 E3 时，将 `--weights` 指向 `weights/reference_E3_best.pt`，并使用一次推理（默认参数）。想先核对一个样例时加 `--limit 2`。

## 交给 B 后

如果选择的方案是新的候选，使用 B 的固定 COCO 验证图片、标注和提示表。两次命令共用这份提示表和 FP32，分别使用各自的权重和推理次数。按粗框平均 IoU 核对降幅是否在 0.5 个百分点以内。双方定版后再跑正式测试。

交付权重 SHA-256 为 `{winning_hash}`。
""", encoding="utf-8")
    files = sorted(file for file in target.rglob("*") if file.is_file())
    checksums = {file.relative_to(target).as_posix(): digest(file) for file in files}
    receipt = target / "SHA256SUMS.txt"
    receipt.write_text("".join(f"{value}  {name}\n" for name, value in checksums.items()), encoding="utf-8")
    archive = target.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for file in [*files, receipt]:
            bundle.write(file, file.relative_to(target).as_posix())
    with zipfile.ZipFile(temporary) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != {*checksums, receipt.name}:
            raise ValueError("Final ZIP failed its contents check.")
        for name, expected in checksums.items():
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Final ZIP hash mismatch: {name}")
    temporary.replace(archive)
    return {"winner": winner, "weights_sha256": winning_hash, "zip_sha256": digest(archive),
            "zip_bytes": archive.stat().st_size, "zip_entries": len(files) + 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("source_zip", type=Path)
    parser.add_argument("vendor_zip", type=Path)
    parser.add_argument("verification", type=Path)
    args = parser.parse_args()
    print(json.dumps(handoff(args.target, args.run, args.report, args.source_zip, args.vendor_zip,
                             args.verification), ensure_ascii=False))


if __name__ == "__main__":
    main()
