"""Fetch pinned release assets or restore them offline, without changing existing results."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj, which
from subprocess import run
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_archives import archive_sets


ROOT = Path(__file__).resolve().parents[2]
REPO = "WkIris/sam-polyp-segmentation"
BASE = "v1.0-experiment-assets"
COURSE = "v2.0-course-final"
PREVIOUS = {
    **{f"E{i}/best.pt": f"exports/eLearning_阶段交接_20261129/outputs/E{i}/best.pt"
       for i in (1, 2, 3)},
    "E4_control/epoch_3.pt": "exports/SAM_E4最后一轮_20261202/control/epoch_3.pt",
    "E4_loose/epoch_3.pt": "exports/SAM_E4最后一轮_20261202/loose/epoch_3.pt",
    "E4_distill/epoch_3.pt": "exports/opt_suite_20261211/stage3_distill/epoch_3.pt",
    "ConvLoRA/best.pt": "exports/opt_suite_20261211/stage4_conv_lora/best.pt",
}


def manifest(directory):
    lines = (ROOT/"followup"/directory/"SHA256SUMS.txt").read_text(encoding="utf-8-sig")
    return {line.split("  ", 1)[1]: line[:64] for line in lines.splitlines() if line}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def obtain(tag, name, sha, offline):
    dest = ROOT / ("exports" if name.endswith(".pth") else "assets") / name
    if not dest.exists():
        if offline or not which("gh"):
            raise SystemExit(f"Place https://github.com/{REPO}/releases/download/{tag}/{name} in {dest.parent}")
        dest.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            print("Downloading", name, flush=True)
            run(["gh", "release", "download", tag, "-R", REPO, "-p", name, "-D", tmp], check=True)
            source = Path(tmp)/name
            if digest(source) != sha:
                raise ValueError(f"SHA-256 mismatch: {name}")
            with source.open("rb") as f, dest.open("xb") as out:
                copyfileobj(f, out)
    if digest(dest) != sha:
        raise ValueError(f"SHA-256 mismatch, existing file left intact: {dest}")
    print("OK", name, flush=True)
    return dest


def extract(archive, mapping, strict=True):
    with ZipFile(archive) as z:
        if strict and (len(z.namelist()) != len(mapping) or set(z.namelist()) != set(mapping)):
            raise ValueError(f"Unexpected member list: {archive}")
        absent = []
        for member, path in mapping.items():
            if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
                raise ValueError(f"Unsafe destination: {path}")
            if path.exists():
                with z.open(member) as stream:
                    if digest(path) != file_digest(stream, "sha256").hexdigest():
                        raise ValueError(f"Different file already exists: {path}. Use a clean clone.")
            else:
                absent.append((member, path))
        for member, path in absent:
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, path.open("xb") as dest:
                copyfileobj(src, dest)
        print(f"{archive.name}: {len(mapping)} files, {len(absent)} restored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true", help="Download original inputs and restore the baseline weights")
    parser.add_argument("--course", action="store_true", help="Restore the 12 course runs and their saved predictions")
    parser.add_argument("--extra", action="store_true", help="Restore the six earlier runs and two foreground models")
    parser.add_argument("--no-probes", action="store_true", help="Leave out saved probe results for new inference")
    parser.add_argument("--offline", action="store_true", help="Only use already downloaded archives")
    args = parser.parse_args()
    if not (args.base or args.course or args.extra):
        parser.error("Select --base, --course, --extra, or a combination")
    if args.base:
        sources = {k: obtain(BASE, k, v, args.offline) for k, v in manifest("prepare").items()}
        extract(sources["finetuned_weights_all.zip"], {k: ROOT/v for k, v in PREVIOUS.items()}, strict=False)
    desired = set()
    if args.course:
        desired.update(("replay-42.zip", "replay-2026.zip", "replay-3407.zip"))
        if not args.no_probes:
            desired.add("probes.zip")
    if args.extra:
        desired.update(("replay-42.zip", "supplement.zip"))
    hashes = manifest("release")
    for name, members in archive_sets():
        if name in desired:
            archive = obtain(COURSE, name, hashes[name], args.offline)
            extract(archive, {p.relative_to(ROOT).as_posix(): p for p in members})


if __name__ == "__main__":
    main()
