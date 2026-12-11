"""Package only foreground experiment scores, training artifacts, scripts and logs."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def candidates(root, scores_only):
    names = ["foreground_train.py", "evaluate_arms.py", "threshold.py", "run_round.sh",
             "test_foreground_train.py", "pack_run.py", "exit.status", "inputs_verified.txt"]
    names += ["threshold/" + f for f in ("paired.csv", "grid_counts.npz", "summary.json")]
    for d in sorted(root.glob("validation_*")):
        if re.fullmatch(r"validation_\d+", d.name):
            names += [f"{d.name}/{f}" for f in ("baseline.csv", "random.csv", "hard.csv", "summary.json")]
    for d in sorted((root / "runs").glob("*")):
        if not re.fullmatch(r"(?:(?:baseline|random|hard)_\d+|smoke_hard)", d.name):
            continue
        run_names = ["config.json", "history.json", "completed.json"]
        run_names += [f"foreground_epoch_{n}.json" for n in range(1, 4)]
        run_names += [f"audit_epoch_{n}.json" for n in range(1, 4)]
        if not scores_only and d.name != "smoke_hard":
            run_names += ["epoch_3.pt"]
        names += ["runs/" + d.name + "/" + f for f in run_names]
    for pattern in ("*.log", "logs/*.log"):
        names += [p.relative_to(root).as_posix() for p in sorted(root.glob(pattern))]
    return names


def regular_under(root, name):
    path = root / name
    return path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root)


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def make_status(root, hashes, docs, exit_code, rejected, scores_only):
    t = docs.get("threshold/summary.json", {})
    threshold_ok = (t.get("status") == "complete" and t.get("images") == 150
                    and bool(hashes.get("threshold/paired.csv")) and bool(hashes.get("threshold/grid_counts.npz"))
                    and hashes["threshold/paired.csv"] == t.get("paired_sha256")
                    and hashes["threshold/grid_counts.npz"] == t.get("counts_sha256"))
    runs, evaluations = {}, {}
    for arm in sorted({key.split("/")[1] for key in hashes if key.startswith("runs/")}):
        pre = f"runs/{arm}/"
        c, done = docs.get(pre+"config.json", {}), docs.get(pre+"completed.json", {})
        last_epoch = 1 if arm == "smoke_hard" else 3
        weight = pre + "epoch_3.pt"
        has_weight = regular_under(root, weight) and (root/weight).stat().st_size > 0
        history = docs.get(pre+"history.json", [])
        ok = (done.get("status") == "complete" and bool(c)
              and done.get("smoke_run") is (arm == "smoke_hard")
              and isinstance(history, list) and len(history) == last_epoch
              and all(pre+f"foreground_epoch_{n}.json" in docs for n in range(1, last_epoch+1))
              and (has_weight or arm == "smoke_hard"))
        runs[arm] = dict(complete=ok, completed_epochs=len(history) if isinstance(history, list) else None,
                         epoch3_available=has_weight, epoch3_in_package=weight in hashes)
    for seed in sorted({k.split("/")[0].split("_")[1] for k in hashes if k.startswith("validation_")}):
        pre = f"validation_{seed}/"
        summary = docs.get(pre+"summary.json", {})
        receipts = summary.get("weights", {})
        complete = (summary.get("split") == "validation" and summary.get("seed") == int(seed)
                    and isinstance(summary.get("passed"), bool)
                    and all(pre+arm+".csv" in hashes and
                            hashes[pre+arm+".csv"] == receipts.get(arm, {}).get("scores_sha256")
                            for arm in ("baseline", "random", "hard")))
        evaluations[seed] = dict(complete=complete, passed=summary.get("passed") if complete else None)
    seeds = ["42"]
    if evaluations.get("42", {}).get("passed") is True:
        seeds += ["2026", "3407"]
    needed_runs = ["smoke_hard", "random_42", "hard_42"]
    needed_runs += [f"{arm}_{s}" for s in seeds[1:] for arm in ("baseline", "random", "hard")]
    complete = (exit_code == 0 and not rejected and threshold_ok
                and all(runs.get(a, {}).get("complete") for a in needed_runs)
                and all(evaluations.get(s, {}).get("complete") for s in seeds))
    state = "complete" if complete else ("failed" if exit_code not in (None, 0) else "partial")
    return dict(state=state, exit_code=exit_code, scores_only=scores_only, threshold_complete=threshold_ok,
                runs=runs, validation=evaluations, required_seeds=seeds, skipped_unfinished_files=rejected,
                seed42_baseline="reused December 2 loose model; see validation_42/summary.json for checkpoint SHA",
                collected_utc=datetime.now(timezone.utc).isoformat())


def pack(root, output, scores_only):
    root = root.resolve()
    if not (root/"run_round.sh").is_file() or not (root/"foreground_train.py").is_file():
        raise ValueError("Expected the dedicated round directory containing run_round.sh and foreground_train.py")
    hashes, docs, rejected = {}, {}, []
    exit_code = None
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("xb")
    try:
        with stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=3) as tar:
            for name in candidates(root, scores_only):
                if not regular_under(root, name):
                    continue
                data = (root/name).read_bytes()
                if not data and not name.endswith(".log"):
                    rejected.append(name)
                    continue
                try:
                    if name.endswith(".json"):
                        docs[name] = json.loads(data)
                    if name == "exit.status":
                        exit_code = int(data.strip())
                except (ValueError, UnicodeError):
                    rejected.append(name)
                    continue
                add_bytes(tar, name, data)
                hashes[name] = digest(data)
            status = make_status(root, hashes, docs, exit_code, rejected, scores_only)
            report = (json.dumps(status, indent=2, sort_keys=True)+"\n").encode()
            add_bytes(tar, "snapshot.json", report)
            hashes["snapshot.json"] = digest(report)
            manifest = "".join(f"{value}  {name}\n" for name, value in sorted(hashes.items()))
            add_bytes(tar, "SHA256SUMS.txt", manifest.encode())
        # Read every member back, including the final gzip trailer.
        import gzip
        with gzip.open(output, "rb") as uncompressed:
            while uncompressed.read(1024*1024):
                pass
        with tarfile.open(output, "r:gz") as tar:
            if set(tar.getnames()) != set(hashes) | {"SHA256SUMS.txt"}:
                raise ValueError("Archive member list mismatch")
            if tar.extractfile("SHA256SUMS.txt").read() != manifest.encode():
                raise ValueError("Archive manifest mismatch")
            for name, expected in hashes.items():
                if digest(tar.extractfile(name).read()) != expected:
                    raise ValueError(f"Archive read-back checksum mismatch: {name}")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    with output.open("rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(1024*1024), b""):
            checksum.update(block)
    print(json.dumps(dict(state=status["state"], members=len(hashes)+1, bytes=output.stat().st_size,
                          archive=str(output), sha256=checksum.hexdigest())), flush=True)
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path, required=True, help="New .tar.gz path")
    p.add_argument("--scores-only", action="store_true", help="Exclude all checkpoint files")
    args = p.parse_args()
    pack(args.root, args.output, args.scores_only)
