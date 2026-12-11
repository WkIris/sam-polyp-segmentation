"""Assemble and check the local A-to-B handoff after cloud result downloads."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def result_table(outputs: Path) -> str:
    lines = [
        "| 模型 | 训练轮数 | 最佳轮 | 贴合框 Dice / IoU | 粗框 Dice / IoU | 训练与验证用时 | 峰值显存 |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for experiment in ("E0", "E1", "E2", "E3"):
        folder = outputs / experiment
        summary_path = folder / "validation" / "summary.json"
        if not summary_path.is_file():
            continue
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        exact, jitter = result["exact"], result["jitter"]
        if experiment == "E0":
            epochs = best = elapsed = peak = "—"
        else:
            with (folder / "history.csv").open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            epochs = len(history)
            best = max(history, key=lambda entry: float(entry["jitter_dice"]))["epoch"]
            elapsed = f'{sum(float(entry["total_seconds"]) for entry in history) / 60:.1f} 分钟'
            peak = f'{max(int(entry["peak_allocated_mib"]) for entry in history) / 1024:.2f} GiB'
        lines.append(
            f'| {experiment} | {epochs} | {best} | {exact["dice"]:.4f} / {exact["iou"]:.4f} | '
            f'{jitter["dice"]:.4f} / {jitter["iou"]:.4f} | {elapsed} | {peak} |'
        )
    return "\n".join(lines)


def unpack(downloads, artifacts):
    artifacts.mkdir(parents=True, exist_ok=True)
    for name in ("E0", "E1", "E2", "E3", "run_metadata"):
        archive = downloads / f"{name}.tar.gz"
        if archive.exists():
            with tarfile.open(archive) as bundle:
                bundle.extractall(artifacts, filter="data")


def package(source, downloads, artifacts, target, rate_record):
    root = Path(__file__).resolve().parents[1]
    unpack(downloads, artifacts)
    for experiment in ("E1", "E2"):
        if not (artifacts / experiment / "verification.json").is_file():
            raise ValueError(f"Unverified required cloud run: {experiment}")
    if not (artifacts / "val_prompts.csv").is_file():
        raise ValueError("Missing fixed validation prompts.")
    if (artifacts / "formal.exit").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Formal training and verification did not exit successfully.")
    code_receipt = artifacts / "deployed_code.sha256"
    for line in code_receipt.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", maxsplit=1)
        current = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if current != expected:
            raise ValueError(f"Handoff code differs from the deployed version: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    inventory = {}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as outgoing:
        def add(name, content):
            outgoing.writestr(name, content)
            inventory[name] = hashlib.sha256(content).hexdigest()

        readme = (root / "README.md").read_text(encoding="utf-8")
        status = "E1、E2、E3 均完成并通过重载验证。"
        if not (artifacts / "E3" / "verification.json").is_file():
            status = "E1、E2 已验收。E3 的实况与接续方式见运行记录。"
        readme = readme.replace(
            "## 用指定样例验证权重",
            f"## A 的验证结果\n\n{status}\n\n"
            f"{result_table(artifacts)}\n\n"
            f"这些结果来自 150 张验证图。正式测试由 B 完成。{rate_record}\n\n"
            "## 用指定样例验证权重",
        )
        add("README.md", readme.encode("utf-8"))
        for path in sorted((root / "sam_polyp").glob("*.py")):
            add(f"sam_polyp/{path.name}", path.read_bytes())
        for path in (root / "ops" / "stage.py", root / "ops" / "run_cloud.sh"):
            add(f"ops/{path.name}", path.read_bytes())
        add("vendor/SAM-6fdee8f.zip", (root / ".sam-work" / "upstream.zip").read_bytes())
        for path in sorted(artifacts.rglob("*")):
            if path.is_file():
                add("outputs/" + path.relative_to(artifacts).as_posix(), path.read_bytes())
        plan = root / "exports" / "SAM息肉分割实施与交接计划.docx"
        add(plan.name, plan.read_bytes())
        with ZipFile(source) as incoming:
            for name in incoming.namelist():
                if name.startswith("sam_polyp/splits/") and not name.endswith("/"):
                    add(name.removeprefix("sam_polyp/"), incoming.read(name))
        outgoing.writestr(
            "SHA256SUMS.txt", "".join(f"{digest}  {name}\n" for name, digest in sorted(inventory.items())),
        )
    with ZipFile(temporary) as check:
        if check.testzip() is not None:
            raise IOError("A handoff ZIP entry failed CRC.")
        for name, digest in inventory.items():
            if hashlib.sha256(check.read(name)).hexdigest() != digest:
                raise IOError(f"Packaged data changed: {name}")
    temporary.replace(target)
    print(result_table(artifacts))
    print(f"{target} ({target.stat().st_size} bytes, {len(inventory)} verified files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--fee", required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="package-", dir=args.downloads) as extracted:
        package(args.source, args.downloads, Path(extracted), args.target, args.fee)
