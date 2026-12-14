"""Prepare the preregistered 37×3 Oxford-IIIT Pet sample. No model or test-score input."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

try:
    from .fetch import DEST, SHA, verify
except ImportError:  # run as python followup/pets/prepare.py
    from fetch import DEST, SHA, verify


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exports/期末提交/补充统计/新一轮对照/pet_manifest.csv"
COCO = ROOT / "assets/COCO_replay300_val100_v20261202.zip"
COCO_INDEX = "a11052722cfcdf95b35e31079b6eaec5b49fa6a61da22761fd483516f7c9aa5c"
COCO_MANIFEST = "51037d797fc134622402381f2648bb3da269de9e80081b5cc227147d0a139c45"
PREFIX = "box-point-v1:20261213:"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected(index):
    pools, seen = defaultdict(list), set()
    for line in index.decode("ascii").splitlines():
        if not line.strip():
            continue
        name, cls, species, breed = line.split()
        check(name not in seen and re.fullmatch(r"[a-zA-Z_]+_[0-9]+", name), f"Bad ID: {name}")
        seen.add(name)
        check(species in ("1", "2") and name[0].isupper() == (species == "1"), name)
        pools[int(cls)].append(dict(image_id=name, class_id=int(cls), species=int(species),
                                    species_name={"1": "cat", "2": "dog"}[species],
                                    breed_id=int(breed), split="test",
                                    pick_sha256=digest((PREFIX + name).encode("ascii"))))
    check(set(pools) == set(range(1, 38)), "Expected 37 official class IDs")
    rows = []
    for cls in sorted(pools):
        pool = sorted(pools[cls], key=lambda r: r["pick_sha256"])
        check(len(pool) >= 3, f"Insufficient samples for class {cls}")
        for rank, row in enumerate(pool[:3], start=1):
            rows.append(dict(**row, rank_within_class=rank))
    check(len(rows) == 111, "Wrong panel size")
    return rows


def read_member(tar, member):
    check(member.isfile() and 0 < member.size <= 32 * 1024**2, f"Unexpected member {member.name}")
    with tar.extractfile(member) as stream:
        data = stream.read()
    check(len(data) == member.size, f"Truncated member {member.name}")
    return data


def collect(tar, folder, ext, rows):
    # Match specific members rather than extracting a tree. Ignore unrelated files and Mac resources.
    names = {f"{folder}/{r['image_id']}.{ext}": r["image_id"] for r in rows}
    out = {}
    for member in tar:
        stem = names.get(member.name)
        if stem is not None:
            check(stem not in out, f"Duplicate member {stem}")
            out[stem] = read_member(tar, member)
    check(set(out) == set(names.values()), f"Missing samples {sorted(set(names.values()) - set(out))}")
    return out


def fingerprint(image):
    # Match evaluate.py exactly, including RGB conversion of grayscale or RGBA and no EXIF transform.
    rgb = image.convert("RGB")
    rgb_hash = digest(f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes())
    thumb = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes()
    return rgb_hash, int.from_bytes(bits, "big")


def coco_reference(path):
    # Only train replay and validation images are needed. Do not open COCO evaluation masks.
    ref = defaultdict(list)
    with ZipFile(path) as z:
        listing, meta = z.read("SHA256SUMS.txt"), z.read("manifests/instances_400.csv")
        check(digest(listing) == COCO_INDEX and digest(meta) == COCO_MANIFEST,
              "COCO replay300 + val100 metadata mismatch")
        hashes = {key: value for value, key in
                  (line.split(maxsplit=1) for line in listing.decode("utf-8-sig").splitlines() if line)}
        entries = list(csv.DictReader(io.StringIO(meta.decode("utf-8-sig"))))
        check(Counter(r["split"] for r in entries) == {"replay": 300, "val": 100}
              and len({r["image_id"] for r in entries}) == 400, "Unexpected COCO groups")
        for r in entries:
            key = r["image_path"].removeprefix("data/COCO-mini-v1/")
            src = {"replay": "train2017", "val": "val2017"}[r["split"]]
            check(key == f"images/{src}/{int(r['image_id']):012}.jpg", "Unexpected COCO file")
            data = z.read(key)
            check(digest(data) == hashes[key], f"COCO image mismatch {key}")
            with Image.open(io.BytesIO(data)) as image:
                rgb, dhash = fingerprint(image)
            ref[r["split"]].append((hashes[key], rgb, dhash, r["image_id"]))
    return ref


def inspect(row, raw, trimap, references):
    with Image.open(io.BytesIO(raw)) as image, Image.open(io.BytesIO(trimap)) as mask:
        check(image.size == mask.size and mask.format == "PNG", f"Size/format problem {row['image_id']}")
        rgb, dhash = fingerprint(image)
        values = np.asarray(mask)
        check(values.ndim == 2 and np.isin(values, [1, 2, 3]).all(), f"Bad trimap {row['image_id']}")
        counts = np.bincount(values.ravel().astype(np.int64), minlength=4)
        check(counts[1] >= 3 and counts[2] > 0, f"No usable foreground/background {row['image_id']}")
        row.update(image_sha256=digest(raw), mask_sha256=digest(trimap),
                   image_mode=image.mode, image_format=image.format, width=image.width, height=image.height,
                   foreground_pixels=int(counts[1]), background_pixels=int(counts[2]),
                   ignored_pixels=int(counts[3]), rgb_sha256=rgb, dhash64=f"{dhash:016x}")
        for group, samples in references.items():
            row[f"{group}_byte_matches"] = sum(sha == row["image_sha256"] for sha, _, _, _ in samples)
            row[f"{group}_rgb_matches"] = sum(value == rgb for _, value, _, _ in samples)
            distance, nearest = min(((dhash ^ other).bit_count(), key) for _, _, other, key in samples)
            row[f"{group}_min_dhash_distance"] = distance
            row[f"{group}_nearest_image_id"] = nearest


def persist(path, data):
    if path.exists():
        found = path.read_bytes()
        if path == OUT:  # A Windows checkout can convert the manifest's LF to CRLF.
            found = found.replace(b"\r\n", b"\n")
        check(found == data, f"Existing artifact differs {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def prepare(root, coco, offline=False):
    offline = offline or not (root / "images.tar.gz").exists()
    verify(root / "annotations.tar.gz", SHA["annotations.tar.gz"])
    if offline:
        check(OUT.is_file() and digest(OUT.read_bytes().replace(b"\r\n", b"\n")) ==
              "a5986167e91258b9dec0433b32c5cdf7a1859a0ae35466e2e62211f4a2a54601",
              "Need the frozen pet_manifest.csv or the official images.tar.gz")
    else:
        verify(root / "images.tar.gz", SHA["images.tar.gz"])
    with tarfile.open(root / "annotations.tar.gz", "r:gz") as annotations:
        index = read_member(annotations, annotations.getmember("annotations/test.txt"))
        rows = selected(index)
        masks = collect(annotations, "annotations/trimaps", "png", rows)
    if offline:
        photos = {r["image_id"]: (root / "selected/images" / (r["image_id"] + ".jpg")).read_bytes()
                  for r in rows}
    else:
        with tarfile.open(root / "images.tar.gz", "r|gz") as images:
            photos = collect(images, "images", "jpg", rows)
    references = coco_reference(coco)
    for row in rows:
        name = row["image_id"]
        inspect(row, photos[name], masks[name], references)
    report = dict(archives=SHA, oxford_test_index_sha256=digest(index), rule=PREFIX,
                  selected=len(rows), breeds=len(set(r["class_id"] for r in rows)),
                  species=dict(Counter(r["species_name"] for r in rows)),
                  modes=dict(Counter(r["image_mode"] for r in rows)),
                  formats=dict(Counter(r["image_format"] for r in rows)),
                  pet_unique_pixels=len({r["rgb_sha256"] for r in rows}),
                  min_foreground=min(r["foreground_pixels"] for r in rows), coco={})
    for group, ref in references.items():
        report["coco"][group] = dict(
            count=len(ref), pairs=len(ref) * len(rows),
            byte_matches=sum(r[f"{group}_byte_matches"] for r in rows),
            rgb_matches=sum(r[f"{group}_rgb_matches"] for r in rows),
            min_dhash_distance=min(r[f"{group}_min_dhash_distance"] for r in rows),
            candidates_le_6=[r["image_id"] for r in rows if r[f"{group}_min_dhash_distance"] <= 6])
    dest = root / "selected"
    for row in rows:
        key = row["image_id"]
        persist(dest / "images" / (key + ".jpg"), photos[key])
        persist(dest / "trimaps" / (key + ".png"), masks[key])
    for group in ("images", "trimaps"):
        check(len(list((dest / group).iterdir())) == 111, f"Unexpected files in selected/{group}")
    lines = io.StringIO(newline="")
    writer = csv.DictWriter(lines, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    manifest = lines.getvalue().encode("utf-8-sig")
    report["manifest_sha256"] = digest(manifest)
    persist(OUT, manifest)
    audit = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    persist(root / "preparation_audit.json", audit.encode("utf8"))
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST, help="Local Oxford archive folder")
    parser.add_argument("--coco", type=Path, default=COCO, help="Frozen COCO replay300 and val100 ZIP")
    parser.add_argument("--offline", action="store_true", help="Recheck the 111 cached originals against the frozen manifest")
    args = parser.parse_args()
    prepare(args.root, args.coco, offline=args.offline)
