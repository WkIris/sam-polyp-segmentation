"""CPU only. Read the freshly built tree with both training loaders. No model creation."""
import argparse
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[2]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=ROOT / ".sam-work/portable/project")
    args = p.parse_args()
    project = args.project.resolve()
    vendor = project.parent / "vendor"
    sys.path[:0] = [str(ROOT), str(project / "baseline")]
    from followup.conv.train import inputs, check_vendor
    import train_matched

    check_vendor(vendor)
    polyp, replay, suites = train_matched.load_inputs(project)
    conv_polyp, conv_suites = inputs(project)
    check((len(polyp), len(replay)) == (700, 300), "Train counts")
    check([r["image_path"] for r in polyp] == [r["image_path"] for r in conv_polyp],
          "Different polyp train order")
    check([(name, len(rows)) for name, rows, _ in suites] == [("Kvasir", 150), ("COCO", 100)],
          "Validation counts")
    for (name, rows, _), (other_name, other_rows) in zip(suites, conv_suites, strict=True):
        check(name == other_name and rows == other_rows, f"{name} validation paths or prompts differ")
    expected = {r[key] for r in polyp + replay + [r for _, rows, _ in suites for r in rows]
                for key in ("image_path", "mask_path")}
    staged = {path.relative_to(project).as_posix() for folder in ("images", "masks")
              for path in (project / "data").glob(f"*/{folder}/**/*") if path.is_file()}
    check(staged == expected and len(expected) == 2500, "Unexpected or missing pixel files")
    print("PASS: both loaders agree on Kvasir train order, all 250 validation records and prompts.")
    print("PASS: pinned SAM imported; only the 2500 expected train/validation images and masks are present.")


if __name__ == "__main__":
    main()

