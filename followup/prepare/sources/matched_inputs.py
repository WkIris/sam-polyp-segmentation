"""Verify the available original inputs without requiring test materials."""

from pathlib import Path

from evaluate_sam import prepare, sha


MISSING_RECEIPTS = {
    "data/COCO-mini-v1/integrity.json",
    "data/COCO-mini-v1/test.json",
}
TEST_IDS_SHA256 = "a44ba9174e1ca10269e96289b2c9cfefdced383e7496aff843206f7c587da03b"


def verify_available(root, lock):
    absent = set()
    for name, expected in lock.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Input resolves outside the project: {name}")
        if name in MISSING_RECEIPTS and not path.exists():
            absent.add(name)
            continue
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Missing or changed input: {name}")
    if absent != MISSING_RECEIPTS or len(lock) != 2521:
        raise ValueError(f"Unrecognized input lock layout: {absent}")
    return len(lock) - len(absent)


def validation_suites(root, coco_rows, manifest):
    samples, path = prepare(root, "val")
    polyp = [
        {
            "image_id": Path(row["filename"]).stem,
            "instance_id": "",
            "image_path": "data/Kvasir-SEG/images/" + row["filename"],
            "mask_path": "data/Kvasir-SEG/masks/" + row["filename"],
            "boxes": row["boxes"],
        }
        for row in samples
    ]
    return [
        ("Kvasir", polyp, path),
        ("COCO", [dict(row, instance_id=row["annotation_id"]) for row in coco_rows], manifest),
    ]


def load_frozen_test_ids(root, read_json):
    path = root / "reference/coco_formal_test_ids.json"
    if sha(path) != TEST_IDS_SHA256:
        raise ValueError("Changed historical test ID receipt")
    image_ids = read_json(path)["image_ids"]
    if len(image_ids) != 200 or len(set(image_ids)) != 200:
        raise ValueError("Expected 200 distinct COCO test IDs")
    return set(image_ids)
