"""Offline split, weight and robustness audit. Never read any formal-test pixels."""
import argparse
from collections import Counter, defaultdict
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "exports"
SPLIT = EXP / "eLearning_阶段交接_20261129"
PAIR = EXP / "SAM_E4最后一轮_20261202"
SUITE = EXP / "opt_suite_20261211"
K, C = "Kvasir", "COCO"
OOD = {"CVC-ClinicDB": 123, "CVC-ColonDB": 76, "ETIS-LaribPolypDB": 196}
MANIFEST = "f87d1db0b45782428631e878397c8888596650109b8743357905ab76b7fd9a85"
LOCK = "250bfaa77441f2c5e7b5fb1565d407739d77f201798d8d4f800d71638ed13d05"


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_bytes())


def split_check():
    path = SPLIT / "splits/manifest.csv"
    ensure(git_digest(path) == MANIFEST, "Unexpected Kvasir assignment file")
    manifest = rows(path)
    assignment = {r["image_id"]: r["split"] for r in manifest}
    ensure(len(assignment) == len(manifest) == 1000, "Duplicate ID")
    groups = {r["image_id"]: r["group_id"] for r in manifest}
    image_hashes = {r["image_sha256"] for r in manifest}
    ensure(len(image_hashes) == 1000, "Duplicate image hash")
    group_counts = {}
    for split, size in (("train", 700), ("val", 150), ("test", 150)):
        expected = {i for i, s in assignment.items() if s == split}
        names = (SPLIT / f"splits/{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        ensure({i + ".jpg" for i in expected} == set(names) and len(names) == len(expected) == size,
               f"ID receipt mismatch: {split}")
        group_counts[split] = len({groups[i] for i in expected})
    ensure(sum(group_counts.values()) == len(set(groups.values())) == 970, "Shared group")
    edges = rows(SPLIT / "splits/grouping_edges.csv")
    for r in edges:
        a, b = r["image_a"], r["image_b"]
        ensure(groups[a] == groups[b] and assignment[a] == assignment[b], "Cross-split candidate")
    return assignment, dict(group_counts=group_counts, unique_image_hashes=len(image_hashes),
                            checked_edges=len(edges), crossing_edges=0)


def sensitivity(delta):
    """Descriptive stress check only, no resampling or parameter selection."""
    values = sorted(100 * x for x in delta.values())
    return dict(n=len(values), mean_pp=mean(values), median_pp=median(values),
                mean_without_five_largest_pp=mean(values[:-5]))


def score_check(assignment):
    ref = rows(PAIR / "validation/sealed_e4.csv")
    old = {r["image_id"]: r for r in rows(SPLIT / "outputs/val_prompts.csv") if r["condition"] == "jitter"}
    keys = ("x0", "y0", "x1", "y1")
    kv = {r["image_id"]: r for r in ref if r["dataset"] == K and r["condition"] == "jitter"}
    cv = {(r["image_id"], r["instance_id"]) for r in ref if r["dataset"] == C}
    ensure(set(old) == set(kv) == {k for k, s in assignment.items() if s == "val"}, "Kvasir IDs")
    ensure(len(cv) == len({k[0] for k in cv}) == 100, "COCO IDs")
    changed = sum(any(float(kv[i][k]) != float(old[i][k]) for k in keys) for i in kv)
    expected = {(K, i, "", p) for i in kv for p in ("exact", "jitter", "loose15", "loose30", "point1")}
    expected |= {(C, i, a, p) for i, a in cv for p in ("exact", "jitter", "point1")}
    files = sorted(SUITE.glob("stage[1234]_*/*per_sample.csv"))
    for f in files:
        table = rows(f)
        got = {(r["dataset"], r["image_id"], r["instance_id"], r["condition"]) for r in table}
        ensure(len(got) == len(table) and got == expected, f"Non-matching validation rows: {f.name}")
    ensure(len(files) == 16, "Unexpected number of validation files")
    ood = rows(SUITE / "stage5_ood_and_figures/ood_per_sample.csv")
    grouped = defaultdict(dict)
    for r in ood:
        g = grouped[r["dataset"], r["model"], r["condition"]]
        ensure(r["image_id"] not in g, "Duplicate external image key")
        g[r["image_id"]] = float(r["dice"])
    ensure(len(grouped) == 54, "Unexpected OOD grid")
    stress = {}
    for ds, count in OOD.items():
        ref_ids = set(grouped[ds, "E0", "jitter"])
        ensure(len(ref_ids) == count, f"{ds} sample count")
        for model in ("E0", "E3", "E4_sealed", "E4_loose", "E4_distill", "ConvLoRA"):
            for prompt in ("jitter", "loose30", "point1"):
                ensure(set(grouped[ds, model, prompt]) == ref_ids, "External cohort mismatch")
        for model, p in (("E4_loose", "loose30"), ("ConvLoRA", "jitter")):
            diffs = {i: grouped[ds, model, p][i] - grouped[ds, "E4_sealed", p][i] for i in ref_ids}
            stress[f"{ds}/{model}-E4/{p}"] = sensitivity(diffs)
    matched = rows(PAIR / "validation/loose_vs_matched_control.csv")
    large = {r["image_id"]: float(r["dice_delta"]) for r in matched
             if r["dataset"] == K and r["condition"] == "loose30"}
    ensure(set(large) == set(kv), "Missing matched control")
    stress["Kvasir/E4_loose-matched_control/loose30"] = sensitivity(large)
    return cv, dict(validation_files=len(files), unique_pairs_per_file=len(expected),
                    early_vs_final_jitter_changed=changed, external_rows=len(ood),
                    external_sizes=OOD, sensitivity=stress)


def check_inputs(project, assignment, cv):
    """Verify the staged training/validation tree against the historical lock before opening pixels."""
    from PIL import Image
    import numpy as np

    project = project.resolve()
    meta = read(PAIR / "loose/config.json")
    lock_path = project / "baseline/retention_inputs_v1.json"
    ensure(digest(lock_path) == LOCK, "Changed original lock")
    lock = read(lock_path)
    receipts = project / "reference/coco_formal_test_ids.json"
    ensure(digest(receipts) == meta["test_id_receipt_sha256"], "Changed COCO ID-only receipt")
    test_ids = set(read(receipts)["image_ids"])
    ensure(len(test_ids) == 200, "Expected 200 held-out COCO IDs")
    for name, key in (("train_matched", "script"), ("matched_inputs", "loader"),
                      ("e4_loose_prompts", "prompt_hook")):
        ensure(digest(project / f"baseline/{name}.py") == meta[f"{key}_sha256"], name)
    for split in ("train", "val", "test"):
        ensure(digest(project / f"splits/{split}.txt") == git_digest(SPLIT / f"splits/{split}.txt"), split)

    # Build an allowlist before any image/mask access. No test prompts or test labels are opened.
    inputs = []
    for i, split in assignment.items():
        if split in ("train", "val"):
            inputs.append((K, split, f"data/Kvasir-SEG/images/{i}.jpg", f"data/Kvasir-SEG/masks/{i}.jpg"))
    coco_ids = set()
    category_counts = {}
    for name, size, origin in (("replay", 300, "train2017"), ("val", 100, "val2017")):
        rel = f"data/COCO-mini-v1/{name}.json"
        ensure(digest(project / rel) == lock[rel], f"Unexpected {name} list")
        listed = read(project / rel)["samples"]
        ensure(len(listed) == size, name)
        if name == "val":
            ensure({(str(r["image_id"]), str(r["annotation_id"])) for r in listed} == cv, "COCO subset")
        category_counts[name] = len({r["category_id"] for r in listed})
        for r in listed:
            i, a = r["image_id"], r["annotation_id"]
            ensure(i not in test_ids and i not in coco_ids and r["source_split"] == origin, "COCO collision")
            ensure(r["image_path"] == f"data/COCO-mini-v1/images/{origin}/{i:012}.jpg" and
                   r["mask_path"] == f"data/COCO-mini-v1/masks/{i:012}_{a}.png", "COCO path")
            coco_ids.add(i)
            inputs.append((C, "val" if name == "val" else "train", r["image_path"], r["mask_path"]))
    allowed = {p for _, _, im, mask in inputs for p in (im, mask)}
    ensure(allowed == {p for p in lock if "/images/" in p or "/masks/" in p}, "Unexpected pixel inventory")
    skip = {"data/COCO-mini-v1/integrity.json", "data/COCO-mini-v1/test.json"}
    for rel, expected in lock.items():
        if rel in skip:
            continue
        path = project / rel
        ensure(path.resolve().is_relative_to(project) and not path.is_symlink(), "Unexpected archive path")
        ensure(digest(path) == expected, f"Changed asset: {rel}")
    ensure(len(lock) == 2521 and len(allowed) == 2500, "Historical manifest size")

    # Reproduce the original pHash filter with low-frequency DCT on grayscale thumbnails.
    dct = np.cos(np.pi / 32 * (np.arange(32) + .5) * np.arange(8)[:, None])
    hashes, thumbnails = defaultdict(list), defaultdict(list)
    for ds, split, im, _ in inputs:
        with Image.open(project / im) as src:
            grey = np.asarray(src.convert("RGB").convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                              dtype=float)
        freq = (dct @ grey @ dct.T).ravel()[1:]
        bits = int.from_bytes(np.packbits(freq > np.median(freq)).tobytes(), "big")
        hashes[ds, split].append(bits)
        # Discard borders: endoscope frames often share a dark circular outline.
        center = grey[5:-5, 5:-5].ravel()
        center = center - center.mean()
        thumbnails[ds, split].append(center / max(np.linalg.norm(center), 1e-12))
    near = {}
    for ds in (K, C):
        distances = [(a ^ b).bit_count() for a in hashes[ds, "train"] for b in hashes[ds, "val"]]
        similarity = np.asarray(thumbnails[ds, "train"]) @ np.asarray(thumbnails[ds, "val"]).T
        near[ds] = dict(pairs=len(distances), min_distance=min(distances),
                        max_central_correlation=float(similarity.max()),
                        central_correlation_above_098=int((similarity > .98).sum()),
                        at_most_6=sum(v <= 6 for v in distances), at_most_10=sum(v <= 10 for v in distances))
    return dict(verified_entries=len(lock) - len(skip), excluded_metadata=sorted(skip), pixel_files=len(allowed),
                unique_images_by_file_hash=len({lock[im] for _, _, im, _ in inputs}),
                coco_ids_including_test=len(coco_ids | test_ids), coco_categories=category_counts,
                train_val_phash=near)


def check_weights(project, base):
    import torch
    torch.set_num_threads(1)
    meta = read(PAIR / "validation/summary.json")
    paths = {
        "E3": project / "handoffs/20261129_A/outputs/E3/best.pt",
        "sealed_e4": project / "reference/E4_replay_epoch3.pt",
        "matched_control": PAIR / "control/epoch_3.pt",
        "loose": PAIR / "loose/epoch_3.pt",
        "distill": SUITE / "stage3_distill/epoch_3.pt",
        "conv": SUITE / "stage4_conv_lora/best.pt",
        "emb_gate": SUITE / "stage2_domain_moe/emb_gate.pt",
        "patch_gate": SUITE / "stage2_domain_moe/patch_gate.pt",
    }
    ensure(digest(base) == meta["base_sha256"], "Base hash")
    info = {}
    for name, path in paths.items():
        actual = digest(path)
        if name in meta["weights"]:
            ensure(actual == meta["weights"][name]["checkpoint_sha256"], name)
        if name == "E3":
            ensure(actual == meta["weights"]["sealed_e4"]["config"]["initial_delta_sha256"], "E3 start")
        record = torch.load(path, map_location="cpu", weights_only=True)
        if "delta" in record:
            ensure(record["sam_revision"] == meta["sam_revision"] and
                   record["base_sha256"] == meta["base_sha256"], f"Different base for {name}")
        tensors = record["delta"] if "delta" in record else record["state_dict"]
        ensure(all(torch.isfinite(t).all().item() for t in tensors.values()), name)
        info[name] = dict(epoch=record.get("epoch"), numel=sum(t.numel() for t in tensors.values()), sha256=actual)
    ensure(len({r["sha256"] for r in info.values()}) == len(info), "Repeated weight file")
    return info


def check_vendor(vendor):
    files = sorted(vendor.rglob("*.py"), key=lambda p: p.relative_to(vendor).as_posix())
    h = sha256()
    for path in files:
        h.update(path.relative_to(vendor).as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    ensure(h.hexdigest() == "177e0262a19e562d976ce228721b2c4b87f8e03385a96627bfa0077c548eb433",
           "Unexpected SAM source tree")
    return dict(source_files=len(files), source_sha256=h.hexdigest())


def check_protocols(project, vendor, base):
    """CPU only. Verify planned schedules and initial parameters without updating a model."""
    import numpy as np
    from PIL import Image
    import torch
    sys.path[:0] = [str(ROOT), str(project / "baseline")]
    from followup.conv import train as conv
    from followup import train_replay as replay
    from evaluate_sam import make_boxes

    conv.check_vendor(vendor)
    ensure(digest(base) == conv.BASE, "Unexpected base hash")
    train, suites = conv.inputs(project)
    orders = []
    for epoch in range(1, 6):
        order = [r["image_id"] for r in conv.order_at(train, 42, epoch)]
        ref = [r["image_id"] for r in train]
        random.Random(f"conv_lora:42:order:{epoch}").shuffle(ref)
        ensure(order == ref, "Shuffling changed")
        orders.append(sha256("\n".join(order).encode()).hexdigest())
    comparisons = 0
    for row in train:
        with Image.open(project / row["mask_path"]) as f:
            truth = np.asarray(f.convert("L")) >= 128
        for epoch in range(1, 6):
            image = row["image_id"]
            key = f"train:42:{epoch}:Kvasir:{image}:"
            box = make_boxes(truth, key)["jitter"]
            ensure(conv.training_box(truth, image, 42, epoch) == box, "Training prompt changed")
            comparisons += 1
    coco = read(project / "data/COCO-mini-v1/replay.json")["samples"]
    selected = [replay.point_ids(coco, 42, epoch) for epoch in range(1, 4)]
    ensure(all(len(ids) == 150 for ids in selected), "Inconsistent point count")
    counts = Counter(key for ids in selected for key in ids)
    ensure(set(counts) == {str(r["image_id"]) for r in coco} and
           Counter(counts.values()) == Counter({1: 150, 2: 150}), "Unpaired click allocation")
    params = {}
    for arm in ("linear", "conv"):
        network, params[arm] = conv.build(base, arm, 42, device="cpu")
        del network
        gc.collect()
    for key in ("shared_init_sha256", "frozen_sha256"):
        ensure(params["linear"][key] == params["conv"][key], f"Non-matching {key}")
    return dict(check="initialization and schedule only", seed=42, torch=str(torch.__version__),
                python=sys.version.split()[0], conv=params, matched_training_boxes=comparisons,
                matched_epoch_orders=orders, validation_sizes={ds: len(rs) for ds, rs in suites},
                replay_point_counts=[len(v) for v in selected],
                instances_with_one_or_two_points=dict(Counter(counts.values())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, help="Prepared train/validation project for input checks")
    ap.add_argument("--base", type=Path, default=EXP / "sam_vit_b_01ec64.pth")
    ap.add_argument("--weights", action="store_true", help="Also verify all eight local weight exports")
    ap.add_argument("--vendor", type=Path, help="Unpacked SAM source directory with segment_anything/")
    ap.add_argument("--protocols", action="store_true", help="Check CPU initialization and schedules")
    ap.add_argument("--out", type=Path, help="Optional JSON output. Otherwise print to stdout only.")
    args = ap.parse_args()
    assignment, splits = split_check()
    cv, scores = score_check(assignment)
    result = dict(kvasir=splits, records=scores)
    if args.project:
        result["inputs"] = check_inputs(args.project, assignment, cv)
    if args.weights:
        ensure(args.project, "Use --weights with --project")
        result["weights"] = check_weights(args.project, args.base)
    if args.vendor:
        result["sam"] = check_vendor(args.vendor)
    if args.protocols:
        ensure(args.project and args.vendor, "Use --protocols with --project and --vendor")
        result["followup"] = check_protocols(args.project.resolve(), args.vendor.resolve(), args.base)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
