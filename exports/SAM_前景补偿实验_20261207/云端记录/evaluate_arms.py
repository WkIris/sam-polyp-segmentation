"""Paired, validation-only screening of the foreground-loss intervention."""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np


HERE = Path(__file__).resolve().parent
METRICS = ('dice', 'iou', 'precision', 'recall')
BOX = ('x0', 'y0', 'x1', 'y1')
ARCHIVE_CSV = 'dcea4bc8a071ee02fcdfe81f59ac85c34a5e8f20f6ae843e279156f628079432'
ARCHIVE_WEIGHT = 'c5dc500a9d8cc201e2e3d8917801760ffcad333e8a810138dbcbc18527848a8b'
GROUPS = 'ab01cbf65f33830d72e2f8bc54b9b9d68dfa73d717087d4a4e7dae9f83521899'


def enrich(rows, expected):
    """Check every prompt and use true mask areas to recover exact TP."""
    enriched = []
    seen = set()
    for row in rows:
        key = (row['dataset'], str(row['image_id']), str(row['instance_id']), row['condition'])
        if key in seen or key not in expected:
            raise ValueError(f'Duplicate or unexpected score {key}')
        seen.add(key)
        area, pixels, box, size_group = expected[key]
        if tuple(float(row[k]) for k in BOX) != tuple(box) or row['area_group'] != size_group:
            raise ValueError(f'Prompt/target differs from manifest for {key}')
        fp, fn = int(row['fp_pixels']), int(row['fn_pixels'])
        if not (0 <= fn <= area and 0 <= fp <= pixels - area and area > 0):
            raise ValueError(f'Impossible pixel counts for {key}')
        tp = area - fn
        dice, iou = 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)
        if not (abs(dice - float(row['dice'])) < 1e-10 and abs(iou - float(row['iou'])) < 1e-10):
            raise ValueError(f'Pixel counts do not reproduce overlap for {key}')
        enriched.append(dict(zip(('dataset', 'image_id', 'instance_id', 'condition'), key),
                             area_group=size_group, **dict(zip(BOX, box)), true_pixels=area,
                             tp_pixels=tp, fp_pixels=fp, fn_pixels=fn, dice=dice, iou=iou,
                             precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / area))
    if seen != set(expected):
        raise ValueError('Incomplete validation prompts')
    return sorted(enriched, key=lambda r: (r['dataset'], r['image_id'], r['instance_id'], r['condition']))


def frozen_protocol(reference, project, suites, stress_boxes, group_file):
    from PIL import Image

    expected = {}
    for domain, records, manifest in suites:
        if reference.file_sha(manifest) != reference.VAL_MANIFESTS[domain]:
            raise ValueError(f'Changed {domain} validation manifest')
        for row in records:
            with Image.open(project / row['mask_path']) as mask:
                size = mask.size
                area = int(np.count_nonzero(np.asarray(mask.convert('L')) >= 128))
            boxes = row['boxes'].copy()
            if domain == 'Kvasir':
                boxes.update(stress_boxes(boxes['exact'], size))
            for condition in reference.PROMPTS[domain]:
                key = domain, str(row['image_id']), str(row['instance_id']), condition
                if key in expected:
                    raise ValueError(f'Duplicate validation target {key}')
                expected[key] = (area, size[0] * size[1], boxes[condition], row.get('area_group', ''))
    if reference.file_sha(group_file) != GROUPS:
        raise ValueError('Changed similarity grouping')
    groups = {r['image_id']: r['group_id'] for r in reference.read_csv(group_file) if r['split'] == 'val'}
    if (len(expected) != 800 or set(groups) != {k[1] for k in expected if k[0] == 'Kvasir'}
            or len(groups) != 150 or len(set(groups.values())) != 146
            or sum(k[0] == 'COCO' and k[3] == 'jitter' and v[3] == 'small' for k, v in expected.items()) != 42):
        raise ValueError('Frozen validation counts differ')
    return expected, groups


def buckets(rows):
    result = {}
    for r in rows:
        result.setdefault(f"{r['dataset']}/{r['condition']}", []).append(r)
        if r['dataset'] == 'COCO' and r['area_group'] == 'small':
            result.setdefault(f"COCO_small/{r['condition']}", []).append(r)
    return result


def averages(rows):
    return {name: dict(n=len(bucket), **{m + '_pct': 100 * mean(r[m] for r in bucket) for m in METRICS})
            for name, bucket in buckets(rows).items()}


def compare(candidate, control, groups, bootstrap):
    baseline = {(r['dataset'], r['image_id'], r['instance_id'], r['condition']): r for r in control}
    paired = []
    for row in candidate:
        other = baseline[(row['dataset'], row['image_id'], row['instance_id'], row['condition'])]
        paired.append(row | {m + '_delta': row[m] - other[m] for m in METRICS})
    summary = {}
    for name, bucket in buckets(paired).items():
        cluster = [groups[r['image_id']] if r['dataset'] == 'Kvasir' else r['image_id'] for r in bucket]
        cluster_ids = np.unique(cluster, return_inverse=True)[1]
        metrics = {}
        for metric in METRICS:
            values = np.array([r[metric + '_delta'] for r in bucket])
            metrics[metric] = {'delta_pp': 100 * float(values.mean()), 'ci95_pp': bootstrap(values, cluster_ids)}
        summary[name] = {'n': len(bucket), 'groups': len(set(cluster)), **metrics}
    return summary


def screen(vs_baseline, vs_random):
    stress = vs_baseline['Kvasir/loose30']
    rand = vs_random['Kvasir/loose30']
    return {
        'loose30_recall_gain_at_least_0.50pp': stress['recall']['delta_pp'] >= .50 - 1e-12,
        'loose30_dice_drop_at_most_0.20pp': stress['dice']['delta_pp'] >= -.20 - 1e-12,
        'loose30_precision_drop_at_most_0.50pp': stress['precision']['delta_pp'] >= -.50 - 1e-12,
        'jitter_dice_drop_at_most_0.20pp': vs_baseline['Kvasir/jitter']['dice']['delta_pp'] >= -.20 - 1e-12,
        'coco_jitter_iou_drop_at_most_0.50pp': vs_baseline['COCO/jitter']['iou']['delta_pp'] >= -.50 - 1e-12,
        'loose30_dice_or_recall_exceeds_random': max(rand[m]['delta_pp'] for m in ('dice', 'recall')) > 1e-12,
    }


def checkpoint_receipt(source, torch, path, arm, seed):
    sha = source.file_sha(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    conf = checkpoint['config']
    archived = sha == ARCHIVE_WEIGHT and seed == 42 and arm == 'baseline'
    label = 'E4_replay_loose' if archived else 'E4_replay_loose_' + arm
    if (checkpoint.get('run_label') != label or checkpoint.get('epoch') != 3
            or checkpoint.get('experiment') != 'E3' or checkpoint.get('sam_revision') != source.SAM_REV
            or (not archived and conf.get('foreground_arm') != arm)):
        raise ValueError(f'Checkpoint arm or epoch mismatch: {arm} at {path}')
    required = dict(run_label=label, seed=seed, mode='replay', epochs=3, learning_rate=1e-5,
                    steps_per_epoch=1000, training_samples={'Kvasir': 700, 'COCO': 300},
                    initial_delta_sha256=source.START_SHA, base_sha256=source.BASE_SHA,
                    training_precision='bf16', evaluation_precision='float32', tf32=False, smoke_run=False)
    if not archived:
        required.update(foreground_fraction=0.2, foreground_aux_weight=0.0 if arm == 'baseline' else 0.10,
                        foreground_domains=['Kvasir'], foreground_resolution='original HxW')
    wrong = [key for key, value in required.items() if conf.get(key) != value]
    if wrong:
        raise ValueError(f'Configuration mismatch for {arm}: {wrong}')
    return {'checkpoint_sha256': sha, 'run_label': label, 'seed': seed, 'epoch': 3,
            'source': 'fresh_inference', 'config': conf}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=HERE.parent / 'e4_final_round_20261202',
                   help='Directory with original evaluate_matched.py and project/')
    p.add_argument('--project', type=Path, help='Override validation data / training support location')
    p.add_argument('--repo', type=Path, required=True, help='Directory containing ops/summarize_trials.py')
    p.add_argument('--groups', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    bg = p.add_mutually_exclusive_group(required=True)
    bg.add_argument('--baseline', type=Path, help='Fresh or archived seed-42 loose-training checkpoint')
    bg.add_argument('--baseline-csv', type=Path, help='Use the pinned 2026-12-02 seed-42 loose.csv')
    p.add_argument('--random', type=Path, required=True)
    p.add_argument('--hard', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    project = (args.project or args.previous / 'project').resolve()
    sys.path[:0] = [str(args.previous.resolve()), str(project / 'baseline'),
                    str(project / 'handoffs/20261129_A'), str(args.repo.resolve())]
    import evaluate_matched as old
    import train_matched as train
    from e4_loose_prompts import stress_boxes
    from ops.summarize_trials import bootstrap_interval
    import torch

    if (not torch.cuda.is_available() or os.environ.get('NVIDIA_TF32_OVERRIDE') != '0'
            or old.file_sha(args.base) != old.BASE_SHA):
        raise ValueError('Expected CUDA, NVIDIA_TF32_OVERRIDE=0 and the original verified base')
    if args.output.exists():
        raise FileExistsError('Use a new output directory')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    _, _, suites = train.load_inputs(project)
    expected, groups = frozen_protocol(old, project, suites, stress_boxes, args.groups)
    receipts, scores = {}, {}
    for arm in ('baseline', 'random', 'hard'):
        path = getattr(args, arm)
        if path:
            receipts[arm] = checkpoint_receipt(old, torch, path, arm, args.seed)
        else:
            if args.seed != 42 or old.file_sha(args.baseline_csv) != ARCHIVE_CSV:
                raise ValueError('Only the pinned seed-42 loose.csv can be reused')
            receipts[arm] = {'source': 'archived_scores', 'seed': 42, 'checkpoint_sha256': ARCHIVE_WEIGHT,
                             'archive_csv_sha256': ARCHIVE_CSV}
    configs = [r['config'] for r in receipts.values() if r.get('config', {}).get('foreground_arm')]
    varied = {'run_label', 'foreground_arm', 'foreground_aux_weight'}
    signature = {k: v for k, v in configs[0].items() if k not in varied}
    if any({k: v for k, v in c.items() if k not in varied} != signature for c in configs[1:]):
        raise ValueError('Matched runs differ in configuration outside the foreground intervention')
    args.output.mkdir(parents=True)
    for arm in ('baseline', 'random', 'hard'):
        path = getattr(args, arm)
        raw = (old.evaluate(torch, train, project, args.base, path, suites, stress_boxes)
               if path else old.read_csv(args.baseline_csv))
        scores[arm] = enrich(raw, expected)
        target = args.output / (arm + '.csv')
        old.write_scores(target, scores[arm])
        receipts[arm]['scores_sha256'] = old.file_sha(target)
        print(f'{arm}: wrote {len(scores[arm])} verified scores', flush=True)
    comparisons = {f'{a}_vs_{b}': compare(scores[a], scores[b], groups, bootstrap_interval)
                   for a, b in [('hard', 'baseline'), ('hard', 'random'), ('random', 'baseline')]}
    gates = screen(comparisons['hard_vs_baseline'], comparisons['hard_vs_random'])
    summary = dict(split='validation', seed=args.seed, fixed_epoch=3, eval='FP32; logit > 0; one mask per box',
                   precision_for_empty_prediction=0, groups_sha256=GROUPS, base_sha256=old.BASE_SHA,
                   eval_script_sha256=old.file_sha(Path(__file__)), frozen_evaluator_sha256=old.file_sha(Path(old.__file__)),
                   runtime=dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda),
                   manifests=old.VAL_MANIFESTS, weights=receipts, averages={a: averages(s) for a, s in scores.items()},
                   comparisons=comparisons, gates=gates, passed=all(gates.values()),
                   uncertainty='Paired 95% image-group bootstrap conditional on this training seed.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Validation screening passed:', summary['passed'], flush=True)


if __name__ == '__main__':
    main()
