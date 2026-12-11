"""The fixed Kvasir split, pixel-space prompts, and shared evaluation rules."""

import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Box = tuple[float, float, float, float]
PixelBox = tuple[int, int, int, int]
PROMPT_VERSION = "sam-polyp-box-v1"
PROMPT_FIELDS = (
    "image_id", "instance_id", "condition", "image_path", "mask_path",
    "x0", "y0", "x1", "y1",
)


@dataclass(frozen=True)
class Sample:
    image_id: str
    instance_id: str | None
    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class Prompt:
    sample: Sample
    condition: str
    box: Box


def read_split(data_root: Path, split: str) -> list[Sample]:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown Kvasir split: {split}")
    data_root = Path(data_root)
    dataset = data_root / "data" / "Kvasir-SEG"
    lines = (data_root / "splits" / f"{split}.txt").read_text(encoding="utf-8-sig")
    samples = []
    for name in filter(None, map(str.strip, lines.splitlines())):
        if Path(name).name != name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Expected an image filename in {split}.txt: {name!r}")
        samples.append(Sample(Path(name).stem, None, dataset / "images" / name, dataset / "masks" / name))
    if not samples or len({sample.image_id for sample in samples}) != len(samples):
        raise ValueError(f"Split {split} is empty or has duplicate image IDs")
    return samples


def load_sample(sample: Sample) -> tuple[Image.Image, np.ndarray]:
    with Image.open(sample.image_path) as source:
        image = source.convert("RGB")
    with Image.open(sample.mask_path) as source:
        if source.size != image.size:
            raise ValueError(f"Image/mask dimensions differ for {sample.image_id}")
        mask = np.asarray(source.convert("L")) >= 128
    return image, mask


def tight_box(mask: np.ndarray) -> PixelBox:
    """Return the first and last foreground pixel indices in XYXY order."""
    columns = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    if not columns.size:
        raise ValueError("A foreground box requires at least one foreground pixel")
    return int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1])


def validate_box(box: Box, image_size: tuple[int, int]) -> None:
    """Check inclusive XYXY coordinates against the original (width, height)."""
    x0, y0, x1, y1 = box
    width, height = image_size
    if not all(map(math.isfinite, box)) or not (0 <= x0 <= x1 < width and 0 <= y0 <= y1 < height):
        raise ValueError(f"Invalid XYXY box {box} for {width} by {height} image")


def jitter_box(mask: np.ndarray, box: PixelBox, *, key: str, seed: int = 42) -> PixelBox:
    """Offset each edge by up to 10% of the tight box's pixel span."""
    x0, y0, x1, y1 = box
    height, width = mask.shape
    dx = (x1 - x0 + 1) // 10
    dy = (y1 - y0 + 1) // 10
    digest = hashlib.sha256(f"{PROMPT_VERSION}:{seed}:{key}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    for _ in range(8):
        left = min(width - 1, max(0, x0 + rng.randint(-dx, dx)))
        top = min(height - 1, max(0, y0 + rng.randint(-dy, dy)))
        right = min(width - 1, max(0, x1 + rng.randint(-dx, dx)))
        bottom = min(height - 1, max(0, y1 + rng.randint(-dy, dy)))
        if left <= right and top <= bottom and mask[top : bottom + 1, left : right + 1].any():
            return left, top, right, bottom
    return box


def make_prompts(data_root: Path, split: str, output: Path, *, seed: int = 42) -> None:
    data_root = Path(data_root)
    rows = []
    for sample in read_split(data_root, split):
        _, mask = load_sample(sample)
        exact = tight_box(mask)
        jitter = jitter_box(mask, exact, seed=seed, key=f"eval:{split}:{sample.image_id}")
        image_path = sample.image_path.relative_to(data_root).as_posix()
        mask_path = sample.mask_path.relative_to(data_root).as_posix()
        for condition, box in (("exact", exact), ("jitter", jitter)):
            rows.append((sample.image_id, "", condition, image_path, mask_path, *box))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PROMPT_FIELDS)
        writer.writerows(rows)


def read_prompts(manifest: Path, data_root: Path) -> list[Prompt]:
    data_root = Path(data_root)
    prompts = []
    seen = set()
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(PROMPT_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Expected prompt columns {', '.join(PROMPT_FIELDS)} in {manifest}")
        for row in reader:
            image_id = (row["image_id"] or "").strip()
            instance_id = (row["instance_id"] or "").strip() or None
            condition = (row["condition"] or "").strip()
            image_path = Path(row["image_path"] or "")
            mask_path = Path(row["mask_path"] or "")
            if not image_id or not condition or any(
                path.anchor or not path.parts or ".." in path.parts for path in (image_path, mask_path)
            ):
                raise ValueError(f"Expected a sample ID, condition, and relative paths on line {reader.line_num}")
            key = image_id, instance_id, condition
            if key in seen:
                raise ValueError(f"Duplicate prompt {key} in {manifest}")
            seen.add(key)
            try:
                box = float(row["x0"]), float(row["y0"]), float(row["x1"]), float(row["y1"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid prompt coordinates on line {reader.line_num}") from error
            x0, y0, x1, y1 = box
            if not all(map(math.isfinite, box)) or not (0 <= x0 <= x1 and 0 <= y0 <= y1):
                raise ValueError(f"Invalid prompt coordinates on line {reader.line_num}")
            sample = Sample(image_id, instance_id, data_root / image_path, data_root / mask_path)
            prompts.append(Prompt(sample, condition, box))
    if not prompts:
        raise ValueError(f"Prompt manifest is empty: {manifest}")
    return prompts


def dice_iou(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    if pred.shape != truth.shape or truth.ndim != 2:
        raise ValueError(f"Expected two masks at the same original size: {pred.shape}, {truth.shape}")
    intersection = int(np.count_nonzero(np.logical_and(pred, truth)))
    total = int(np.count_nonzero(pred) + np.count_nonzero(truth))
    if not total:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)


def overlay(image: Image.Image, mask: np.ndarray, box: Box) -> Image.Image:
    validate_box(box, image.size)
    if mask.shape != (image.height, image.width):
        raise ValueError("Overlay mask must have the image's original dimensions")
    alpha = Image.fromarray(np.where(mask, 110, 0).astype(np.uint8))
    result = Image.composite(Image.new("RGB", image.size, "#20e292"), image.convert("RGB"), alpha)
    ImageDraw.Draw(result).rectangle(box, outline="#ffce45", width=max(1, min(image.size) // 240))
    return result
