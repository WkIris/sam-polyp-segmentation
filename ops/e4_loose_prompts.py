"""Box-only intervention for the half-open coordinates of B's replay run."""

from hashlib import sha256
from random import Random


PROBABILITY = 0.25
OUTWARD_RANGE = (0.10, 0.25)
VERSION = "e4-kvasir-loose-v1"


def _expand(box, image_size, margins):
    x0, y0, x1, y1 = box
    width, height = image_size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Expected a valid half-open box, got {box} for {image_size}.")
    left, top, right, bottom = margins
    box_width, box_height = x1 - x0, y1 - y0
    return (max(0.0, x0 - left * box_width), max(0.0, y0 - top * box_height),
            min(float(width), x1 + right * box_width), min(float(height), y1 + bottom * box_height))


def replay_training_box(domain, original_box, tight_box, image_size, *, seed, epoch, image_id):
    """Only expand selected Kvasir prompts. Do not change COCO or the replay RNG."""
    if domain == "coco":
        return original_box
    if domain != "kvasir":
        raise ValueError(f"Unexpected domain: {domain}.")
    key = f"{VERSION}:{seed}:{epoch}:{image_id}".encode()
    rng = Random(int.from_bytes(sha256(key).digest()[:8], "big"))
    if rng.random() >= PROBABILITY:
        return original_box
    return _expand(tight_box, image_size, [rng.uniform(*OUTWARD_RANGE) for _ in range(4)])


def stress_boxes(tight_box, image_size):
    """The pressure conditions from the fixed half-open validation probe."""
    return {name: _expand(tight_box, image_size, (fraction,) * 4)
            for name, fraction in (("loose15", 0.15), ("loose30", 0.30))}


def vote_boxes(box, image_size):
    """Derive two extra inference prompts from the supplied box alone."""
    return tuple(_expand(box, image_size, (fraction,) * 4) for fraction in (-0.05, 0.05))
