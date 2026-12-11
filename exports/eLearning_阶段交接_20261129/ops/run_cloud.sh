#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
revision=6fdee8f2727f4506cfbbe553e23b895e27956588
export PYTHONPATH="$PWD/vendor/segment-anything-$revision:$PWD"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=checkpoints/sam_vit_b_01ec64.pth
dataset=dataset
prompts=outputs/val_prompts.csv
common=(--base "$base" --data-root "$dataset" --val-prompts "$prompts" --cache feature_cache)

run_single() {
    local experiment=$1
    shift
    python -m sam_polyp.train "${common[@]}" --experiment "$experiment" --run "outputs/$experiment" "$@"
}

verify_and_archive() {
    local experiment=$1
    local folder="outputs/$experiment"
    local weight=()
    if [[ $experiment != E0 ]]; then
        weight=(--weights "$folder/best.pt")
    fi
    python -m sam_polyp.evaluate score --base "$base" --manifest "$prompts" --data-root "$dataset" \
        --output "$folder/validation" --preview 20 "${weight[@]}"
    python -m sam_polyp.evaluate score --base "$base" --manifest "$prompts" --data-root "$dataset" \
        --output "$folder/reload_check" --limit 2 "${weight[@]}"
    python -m sam_polyp.verify "$folder" "$experiment"
    tar -czf "outputs/$experiment.tar.gz.part" -C outputs "$experiment"
    mv "outputs/$experiment.tar.gz.part" "outputs/$experiment.tar.gz"
}

case "${1:-}" in
    pilot)
        sha256sum -c checkpoints/original.sha256
        test ! -e "$dataset/splits/test.txt"
        python -m unittest sam_polyp.test_training sam_polyp.test_data sam_polyp.test_model
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > outputs/gpu.csv
        python -m pip freeze > outputs/environment.txt
        python -m sam_polyp.evaluate prompts --split val --data-root "$dataset" --output "$prompts"
        run_single E0
        tar -czf outputs/E0.tar.gz.part -C outputs E0
        mv outputs/E0.tar.gz.part outputs/E0.tar.gz
        python -m sam_polyp.train "${common[@]}" --experiment E1 --run outputs/overfit \
            --epochs 3 --train-limit 20 --overfit --audit
        run_single E1 --epochs 1 --audit
        run_single E2 --epochs 1 --audit
        run_single E3 --epochs 1 --audit
        ;;
    e3-recompute)
        touch outputs/E3/recompute.enabled
        run_single E3 --epochs 1 --audit --recompute
        ;;
    formal)
        epochs=$2
        [[ $epochs =~ ^[0-9]+$ && $epochs -ge 5 && $epochs -le 30 ]]
        for experiment in E1 E2 E3; do
            folder="outputs/$experiment"
            if [[ -e "$folder/last.pt" ]]; then
                compute=()
                if [[ -e "$folder/recompute.enabled" ]]; then
                    compute=(--recompute)
                fi
                if [[ ! -e "outputs/$experiment.tar.gz" ]]; then
                    run_single "$experiment" --epochs "$epochs" --resume "${compute[@]}"
                    verify_and_archive "$experiment"
                fi
            elif [[ $experiment != E3 ]]; then
                echo "Missing pilot checkpoint $folder/last.pt" >&2
                exit 1
            fi
        done
        ;;
    *)
        printf 'usage: %s pilot | e3-recompute | formal EPOCHS\n' "$0" >&2
        exit 2
        ;;
esac
