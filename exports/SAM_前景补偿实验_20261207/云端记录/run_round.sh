#!/usr/bin/env bash
set -euo pipefail
job="$(cd -- "$(dirname -- "$0")" && pwd -P)"
cd "$job"
root=/workspace/sam-polyp-a-20261125
prev="$root/outputs/e4_final_round_20261202"
project="$prev/project"
groups="$prev/groups/val_groups.csv"
base="$root/checkpoints/sam_vit_b_01ec64.pth"
export PYTHONPATH="$root/vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588"
export PYTHONUNBUFFERED=1 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9>"$job/process.lock"
flock -n 9 || exit 79
trap 'status=$?; echo "$status" > "$job/exit.status"; date -Is >> "$job/active.log"' EXIT
log() { echo "$(date -Is) $*" | tee -a "$job/active.log"; }
checkpoint() {
    case "$1:$2" in
        42:baseline) echo "$project/runs/matched_loose/epoch_3.pt" ;;
        *) echo "$job/runs/$2_$1/epoch_3.pt" ;;
    esac
}
train_arm() {
    local seed="$1" arm="$2" dir="$job/runs/${2}_${1}" extra=()
    if [[ -f "$dir/completed.json" && -s "$dir/epoch_3.pt" ]]; then return; fi
    if [[ -s "$dir/last.pt" ]]; then extra+=(--resume); fi
    if [[ -d "$dir" && ! -s "$dir/last.pt" ]]; then
        dir_save="$(mktemp -d "$job/interrupted.XXXXXX")"
        mv -- "$dir" "$dir_save/"
    fi
    log "train seed=$seed arm=$arm"
    python foreground_train.py --project "$project" --base "$base" --arm "$arm" --seed "$seed" --output "$dir" "${extra[@]}"
}
keep_partial() {
    local dir="$1" save
    if [[ -d "$dir" ]]; then save="$(mktemp -d "$job/interrupted.XXXXXX")"; mv -- "$dir" "$save/"; fi
}
screen() {
    local seed="$1" out="$job/validation_$1"
    if [[ "$seed" != 42 ]]; then train_arm "$seed" baseline; fi
    train_arm "$seed" random
    train_arm "$seed" hard
    if [[ ! -s "$out/summary.json" ]]; then
        keep_partial "$out"
        log "evaluation seed=$seed"
        python evaluate_arms.py --previous "$prev" --project "$project" --repo "$prev" --groups "$groups" --base "$base" --baseline "$(checkpoint "$seed" baseline)" --random "$(checkpoint "$seed" random)" --hard "$(checkpoint "$seed" hard)" --seed "$seed" --output "$out"
    fi
}
log "start"
if [[ ! -s threshold/summary.json ]]; then
    keep_partial "$job/threshold"
    log "threshold calibration"
    python threshold.py --project "$project" --base "$base" --groups "$groups" --control "$project/runs/matched_e4/epoch_3.pt" --loose "$(checkpoint 42 baseline)" --output "$job/threshold"
fi
if [[ ! -f "$job/runs/smoke_hard/completed.json" ]]; then
    keep_partial "$job/runs/smoke_hard"
    log "smoke"
    python foreground_train.py --project "$project" --base "$base" --arm hard --seed 42 --smoke --output "$job/runs/smoke_hard"
fi
screen 42
if python -c 'import json,sys;sys.exit(0 if json.load(open("validation_42/summary.json"))["passed"] else 1)'; then
    log "seed 42 passed predefined screen; replicate"
    screen 2026
    screen 3407
else
    log "seed 42 did not pass; stop at screening"
fi
log "completed"
