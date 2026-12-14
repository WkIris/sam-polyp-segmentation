"""Pack only the archived training artifacts, preserving original run paths."""
from pathlib import Path
from hashlib import file_digest
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import argparse


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / ".sam-work/course_runs"
OLD = ROOT / ".sam-work/followup_1212/full"


def run_files(folder, conv=False):
    for name in ("config.json", "history.json", "completed.json"):
        yield folder / name
    for n in range(1, 6 if conv else 4):
        yield folder / f"epoch_{n}.pt"
        yield folder / f"val_epoch_{n}_per_sample.csv"
        yield folder / (f"train_epoch_{n}.json" if conv else f"train_{n}.csv")
    if conv:
        yield folder / "best.pt"
        yield folder / "best_val_per_sample.csv"


def archive_sets():
    labels = ["E3"]
    for seed in (42, 2026, 3407):
        members = []
        for arm in ("normal", "boxes", "mixed", "joint"):
            labels.append(f"{seed}_{arm}")
            folder = OLD/arm if seed == 42 and arm in ("boxes", "mixed") else RUNS/str(seed)/arm
            members.extend(run_files(folder))
        yield f"replay-{seed}.zip", members
    probes = [RUNS/"probes"/(key+suffix) for key in labels
              for suffix in (".json", "_Kvasir.csv", "_COCO.csv", "_Pet.csv")]
    yield "probes.zip", probes
    extra = []
    for arm in ("dual", "mask", "linear", "conv"):
        extra.extend(run_files(OLD/arm, conv=arm in ("linear", "conv")))
    for key in ("boxes", "dual", "E0", "E4", "loose", "mask", "mixed"):
        for ds in ("Kvasir", "COCO", "Pet"):
            extra.append(OLD.parent/"natural_eval/full"/f"{key}_{ds}.csv")
    for arm in ("hard_42", "random_42"):
        extra.append(ROOT/"exports/SAM_前景补偿实验_20261207/云端记录/runs"/arm/"epoch_3.pt")
    yield "supplement.zip", extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    out = parser.parse_args().destination
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in archive_sets():
        if len(set(paths)) != len(paths) or not all(p.is_file() for p in paths):
            raise ValueError(f"Missing or duplicate source in {name}")
        target = out / name
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
            for path in sorted(paths):
                info = ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 12, 14, 0, 0, 0))
                info.create_system = 3
                z.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=3)
        with ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError(f"Corrupt output: {name}")
        with target.open("rb") as f:
            print(file_digest(f, "sha256").hexdigest(), name, sep="  ", flush=True)


if __name__ == "__main__":
    main()
