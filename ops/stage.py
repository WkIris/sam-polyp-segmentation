"""Build a cloud dataset archive with strictly train/validation images and masks."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile


def stage(source_path: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".tmp").open("wb") as temporary:
        with ZipFile(source_path) as source, ZipFile(temporary, "w") as output:
            root = "sam_polyp/"
            split_names = {
                split: source.read(f"{root}splits/{split}.txt")
                for split in ("train", "val")
            }
            used = set()
            for split, length in (("train", 700), ("val", 150)):
                names = split_names[split].decode("utf-8").splitlines()
                if len(names) != length or len(set(names)) != length or used.intersection(names):
                    raise ValueError(f"Unexpected membership for split {split}")
                used.update(names)
                name = f"splits/{split}.txt"
                output.writestr(name, split_names[split])
                for image in names:
                    if re.fullmatch(r"[a-z0-9]+\.jpg", image) is None:
                        raise ValueError(f"Unexpected image name {image!r}")
                    for kind in ("images", "masks"):
                        name = f"data/Kvasir-SEG/{kind}/{image}"
                        output.writestr(name, source.read(root + name))
            output.writestr("cloud_subset.json", json.dumps({
                "grouped_split_version": "kvasir_grouped_v1",
                "split_counts": {"train": 700, "val": 150},
                "original_split_hashes": {key: hashlib.sha256(body).hexdigest() for key, body in split_names.items()},
            }, indent=2))
    destination.with_suffix(".tmp").replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.source, args.destination)
