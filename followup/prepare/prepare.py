"""Rebuild six-arm train/validation inputs using Git files and five release ZIPs.

Never extract an archive wholesale. Authenticate ID lists and derive an exact
development-only allowlist *before* opening any image or mask.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tempfile
from zipfile import ZipFile, BadZipFile

if __package__:
    from .sources.adapt import render
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "sources"))
    from adapt import render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ZIPS = {
    "polyp": ("KvasirSEG_data_splits_v1.zip", "交给A_KvasirSEG_数据与固定划分_v1.zip"),
    "coco": ("COCO_replay300_val100_v20261202.zip", "COCO_回放300_验证100_实例包_20261202.zip"),
    "handoff": ("B_handoff_E4_replay_v20261130.zip", "B_评测交接包_E4_replay与粗框_20261130.zip"),
    "scripts": ("E4_replay_scripts_logs_v20261202.zip", "E4_replay_训练脚本与日志_20261202.zip"),
}
BASE = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
SAM = "a1e5e63bb5e7146a10fabe7a8b5e2a905d8bc74dd222f2dae125ca82dbd3df03"
REVISION = "6fdee8f2727f4506cfbbe553e23b895e27956588"
E3 = "handoffs/20261129_A/outputs/E3/best.pt"
LOCK = "baseline/retention_inputs_v1.json"
OMIT = {"data/COCO-mini-v1/test.json", "data/COCO-mini-v1/integrity.json"}
EXTRA = {
    LOCK: "250bfaa77441f2c5e7b5fb1565d407739d77f201798d8d4f800d71638ed13d05",
    "baseline/train_retention.py": "dc1ea559765bc6557175e4e2c30ac88dece9122a10c10905bd83e1ba83cc8ad3",
    "baseline/train_matched.py": "4b2672ef58533890cab0b3e414e7a75529bc549eefdaecb0ce45640aae957c76",
    "baseline/matched_inputs.py": "f9b222b588b777b761051419229dcce8d815ecf34078dbc66751601283a5b406",
    "baseline/e4_loose_prompts.py": "9cef451278d1829a09e654fd81e924a190ef4b886d214276bd023920447f103c",
    "reference/coco_formal_test_ids.json": "a44ba9174e1ca10269e96289b2c9cfefdced383e7496aff843206f7c587da03b",
    "reference/E4_replay_epoch3.pt": "1a1fbebfcb585880e7106e7206d015f33656a74ae56edfed0eadbf77a321146c",
}
POLYP = "data/Kvasir-SEG/"
COCO = "data/COCO-mini-v1/"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def authenticate(data, expected, label):
    check(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {label}")
    return data


def pick(folder, names):
    for name in names:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"Missing in {folder}: {' or '.join(names)}")


def weight_sources(args, e3_sha):
    """Match the two exact files even if their paths inside the weight ZIP change."""
    bundle = args.weights or args.assets / "finetuned_weights_all.zip"
    e3, sam = args.e3, args.sam_zip
    if args.weights or (bundle.is_file() and not (e3 and sam)):
        with ZipFile(bundle) as z:
            by_sha = {}
            for entry in z.infolist():
                if entry.file_size in (16_869_344, 37_311):
                    data = z.read(entry)
                    by_sha[hashlib.sha256(data).hexdigest()] = data
            check(e3 or e3_sha in by_sha, f"Expected E3 not found in {bundle}. Supply --e3.")
            check(sam or SAM in by_sha, f"Expected SAM source not found in {bundle}. Supply --sam-zip.")
            return e3.read_bytes() if e3 else by_sha[e3_sha], sam.read_bytes() if sam else by_sha[SAM]
    # Earlier handoff directory, for contributors working from the original exports.
    folder = Path("eLearning_阶段交接_20261129")
    folders = [Path("exports") / folder, folder, Path(".")]
    e3 = e3 or pick(args.assets, [str(p / "outputs/E3/best.pt") for p in folders])
    sam = sam or pick(args.assets, [str(p / "vendor/SAM-6fdee8f.zip") for p in folders])
    return e3.read_bytes(), sam.read_bytes()


def development_paths(metadata):
    """Return only training/validation pixels, and check split counts and disjointness."""
    allowed = set()
    k = {s: metadata[f"splits/{s}.txt"].decode("utf-8-sig").splitlines()
         for s in ("train", "val", "test")}
    check([len(v) for v in k.values()] == [700, 150, 150] and
          len(set().union(*k.values())) == 1000, "Kvasir split overlap or wrong counts")
    boxes = json.loads(metadata["prompts/val_boxes_v1.json"])["samples"]
    check([r["filename"] for r in boxes] == k["val"], "Kvasir validation order mismatch")
    for name in k["train"] + k["val"]:
        allowed.update({POLYP + "images/" + name, POLYP + "masks/" + name})

    held_out = json.loads(metadata["reference/coco_formal_test_ids.json"])["image_ids"]
    used = set(held_out)
    check(len(used) == len(held_out) == 200, "Bad historical COCO ID receipt")
    for split, origin, count in (("replay", "train2017", 300), ("val", "val2017", 100)):
        rows = json.loads(metadata[COCO + split + ".json"])["samples"]
        check(len(rows) == count, f"COCO {split} count")
        for row in rows:
            image_id = int(row["image_id"])
            check(row["source_split"] == origin and image_id not in used, f"COCO {split} ID: {image_id}")
            used.add(image_id)
            allowed.update({row["image_path"], row["mask_path"]})
    check(len(allowed) == 2500, "Duplicate image or mask paths")
    return allowed


def member(z, name):
    info = z.getinfo(name)
    check(info.file_size <= 32 * 1024 * 1024, f"Unexpected member length: {name}")
    return z.read(info)


def local_text(path):
    # Git checkouts on Windows can translate LF to CRLF.
    return path.read_text(encoding="utf-8-sig").encode("utf-8")


def project_files(args, zips):
    scripts, handoff = zips["scripts"], zips["handoff"]
    metadata = {LOCK: authenticate(member(scripts, LOCK), EXTRA[LOCK], LOCK)}
    lock = json.loads(metadata[LOCK])
    check(len(lock) == 2521 and OMIT <= lock.keys(), "Unexpected release layout")
    sha = {k: v for k, v in lock.items() if k not in OMIT} | EXTRA
    metadata[E3], vendor = weight_sources(args, lock[E3])
    authenticate(vendor, SAM, "SAM-6fdee8f.zip")
    for name in ("splits/train.txt", "splits/val.txt", "splits/test.txt", "prompts/val_boxes_v1.json"):
        metadata[name] = member(handoff, name)
    for name in ("replay.json", "val.json"):
        metadata[COCO + name] = member(zips["coco"], "manifests/" + name)
    metadata["reference/coco_formal_test_ids.json"] = local_text(HERE / "sources/coco_formal_test_ids.json")
    metadata["reference/E4_replay_epoch3.pt"] = member(handoff, "weights/E4_replay_epoch3.pt")
    metadata["baseline/matched_inputs.py"] = local_text(HERE / "sources/matched_inputs.py")
    metadata["baseline/e4_loose_prompts.py"] = local_text(ROOT / "ops/e4_loose_prompts.py")
    archived = member(scripts, "baseline/train_retention.py")
    metadata["baseline/train_retention.py"] = archived
    metadata["baseline/train_matched.py"] = render(archived)
    for name in sha.keys() - metadata.keys():
        if name.startswith(("baseline/", "handoffs/20261129_A/sam_polyp/")):
            metadata[name] = member(scripts, name)
    for name, data in metadata.items():
        authenticate(data, sha[name], name)
    allowed = development_paths(metadata)
    check(allowed == sha.keys() - metadata.keys(), "Pixel allowlist differs from sealed input manifest")
    return metadata, vendor, allowed, sha


def put(root, name, data):
    rel = PurePosixPath(name)
    check(not rel.is_absolute() and ".." not in rel.parts and "\\" not in name and ":" not in name,
          f"Unsafe member: {name}")
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def assemble(args, project, vendor):
    with ExitStack() as stack:
        zips = {k: stack.enter_context(ZipFile(pick(args.assets, names))) for k, names in ZIPS.items()}
        metadata, sam, allowed, sha = project_files(args, zips)
        for name, data in metadata.items():
            put(project, name, data)
        for name in sorted(allowed):
            if name.startswith(POLYP):
                data = member(zips["polyp"], "sam_polyp/" + name)
            else:
                check(name.startswith(COCO), name)
                data = member(zips["coco"], name.removeprefix(COCO))
            put(project, name, authenticate(data, sha[name], name))
    prefix = "segment-anything-" + REVISION + "/"
    with ZipFile(io.BytesIO(sam)) as src:
        for name in src.namelist():
            check(name.startswith(prefix), f"Unexpected SAM revision: {name}")
            if not name.endswith("/"):
                put(vendor, name.removeprefix(prefix), member(src, name))
    # Verify bytes actually written before promoting the staged tree.
    check(len(list(vendor.rglob("*.py"))) == 16, "Incomplete SAM sources")
    for name, expected in sha.items():
        authenticate((project / name).read_bytes(), expected, name)
    return len(sha), len(allowed)


def run(args):
    out = args.out.resolve()
    vendor = out.parent / "vendor"
    check(out != vendor and not any(p.exists() or p.is_symlink() for p in (out, vendor)),
          "Output project and sibling vendor must both be new. Choose another parent with --out.")
    base = args.base or pick(args.assets, ["sam_vit_b_01ec64.pth", "exports/sam_vit_b_01ec64.pth",
                                      str(ROOT / "exports/sam_vit_b_01ec64.pth")])
    with base.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == BASE, f"Wrong SAM ViT-B weight: {base}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stage-", dir=out.parent) as tmp:
        stage = Path(tmp)
        files, pixels = assemble(args, stage / "project", stage / "vendor")
        (stage / "vendor").rename(vendor)
        (stage / "project").rename(out)
    print(f"PASS: 2519 archived inputs + {len(EXTRA)} additional files = {files}; {pixels} images/masks.")
    print("Kvasir train/val 700/150; COCO replay/val 300/100; no held-out pixels or prompts.")
    print(f'--project "{out}" --vendor "{vendor}" --base "{base.resolve()}"')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT / "assets" if (ROOT / "assets/KvasirSEG_data_splits_v1.zip").is_file() else Path.cwd(),
                   help="Folder containing Release assets")
    p.add_argument("--out", type=Path, default=ROOT / ".sam-work/portable/project")
    p.add_argument("--base", type=Path, help="Original sam_vit_b_01ec64.pth (verified in place)")
    p.add_argument("--weights", type=Path, help="Explicit finetuned_weights_all.zip")
    p.add_argument("--e3", type=Path, help="Alternative exported E3 best.pt")
    p.add_argument("--sam-zip", type=Path, help="Alternative exported SAM-6fdee8f.zip")
    try:
        run(p.parse_args())
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()

