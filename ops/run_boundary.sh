#!/usr/bin/env bash
set -euo pipefail

project=$(realpath "$1")
run=$(realpath "$2")
source_dir=$(cd "$(dirname "$0")/.." && pwd)
revision=6fdee8f2727f4506cfbbe553e23b895e27956588
export PYTHONPATH="$source_dir:$project/vendor/segment-anything-$revision"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

base="$project/checkpoints/sam_vit_b_01ec64.pth"
baseline="$project/outputs/E3/best.pt"
dataset="$project/dataset"
prompts="$project/outputs/val_prompts.csv"
cd "$run"

sha256sum --check > input_verification.txt <<EOF
ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912  $base
8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990  $baseline
be1b2e75e329a58ed9084b446f5a1ee8dd78ae63ab7eccc8515d2c85d283e8e3  $dataset/splits/train.txt
bc235a15ecd4ec056407d2d244b96e25f5ef50ade7c062755f8954798527d4f3  $dataset/splits/val.txt
1df5677665e5e39c72268d1eefb3280d6b75035e3ee3aaa3b5e4571a1c664342  $prompts
EOF
test ! -e "$dataset/splits/test.txt"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  python -c 'import platform, torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(platform.python_version(), torch.__version__, torch.version.cuda)'
} > environment.txt

train_args=(--base "$base" --data-root "$dataset" --experiment E3 --precision bf16 --seed 42 --loss boundary_bce --audit)
if [[ ! -s smoke/last.pt ]]; then
    head -n 3 "$prompts" > smoke_prompts.csv
    python -m sam_polyp.train "${train_args[@]}" --val-prompts smoke_prompts.csv --run smoke --epochs 1 --train-limit 8 | tee smoke.log
fi
test -s smoke/gradient_audit.json

resume=()
if [[ -s train/last.pt ]]; then
    resume=(--resume)
fi
python -m sam_polyp.train "${train_args[@]}" --val-prompts "$prompts" --run train --epochs 5 "${resume[@]}" | tee -a train.log

export NVIDIA_TF32_OVERRIDE=0
score_args=(--base "$base" --data-root "$dataset" --precision fp32 --boundary-iou)
python -m sam_polyp.evaluate score "${score_args[@]}" --manifest "$prompts" --weights "$baseline" --output E3 | tee E3_score.log
python -m sam_polyp.evaluate score "${score_args[@]}" --manifest "$prompts" --weights train/best.pt --output E3_boundary | tee E3_boundary_score.log

python - "$prompts" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path


def read(path):
    with open(path, encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def key(row):
    return row['image_id'], row['condition'], *(float(row[name]) for name in ('x0', 'y0', 'x1', 'y1'))


prompts = read(sys.argv[1])
baseline = read('E3/metrics.csv')
candidate = read('E3_boundary/metrics.csv')
assert len(prompts) == len(baseline) == len(candidate) == 300
assert len({row['image_id'] for row in prompts}) == 150
assert list(map(key, prompts)) == list(map(key, baseline)) == list(map(key, candidate))
metrics = ('dice', 'iou', 'boundary_iou')
comparison = {}
for condition in ('exact', 'jitter'):
    pairs = [(left, right) for left, right in zip(baseline, candidate) if left['condition'] == condition]
    assert len(pairs) == 150
    scores = {}
    for metric in metrics:
        old = math.fsum(float(left[metric]) for left, _ in pairs) / len(pairs)
        new = math.fsum(float(right[metric]) for _, right in pairs) / len(pairs)
        assert 0 <= old <= 1 and 0 <= new <= 1
        scores[metric] = {'E3': old, 'E3_boundary': new, 'change_pp': (new - old) * 100}
    comparison[condition] = scores
rough = comparison['jitter']
comparison['send_for_coco_validation'] = rough['boundary_iou']['change_pp'] >= 1 and rough['dice']['change_pp'] >= -0.5
Path('comparison.json').write_text(json.dumps(comparison, indent=2) + '\n', encoding='utf-8')

rough_pairs = [(p, a, b) for p, a, b in zip(prompts, baseline, candidate) if p['condition'] == 'jitter']
hard = sorted(rough_pairs, key=lambda r: float(r[1]['dice']))[:3]
ids = {p['image_id'] for p, _, _ in hard}
others = [p for p in rough_pairs if p[0]['image_id'] not in ids]
gain = lambda pair: float(pair[2]['boundary_iou']) - float(pair[1]['boundary_iou'])
examples = hard + [max(others, key=gain), min(others, key=gain)]
with open('review_prompts.csv', 'w', encoding='utf-8', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=list(prompts[0]))
    writer.writeheader()
    writer.writerows(row[0] for row in examples)
PY

python -m sam_polyp.evaluate score "${score_args[@]}" --manifest review_prompts.csv --weights "$baseline" --output review/E3 --preview 5
python -m sam_polyp.evaluate score "${score_args[@]}" --manifest review_prompts.csv --weights train/best.pt --output review/E3_boundary --preview 5
tar -czf artifacts.tar.gz.part input_verification.txt environment.txt smoke.log smoke/gradient_audit.json \
    train.log train/config.json train/history.csv train/gradient_audit.json train/best.pt \
    E3 E3_boundary E3_score.log E3_boundary_score.log comparison.json review_prompts.csv review
mv -T artifacts.tar.gz.part artifacts.tar.gz
