#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_TF32_OVERRIDE=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

BASE=/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211
cd "$BASE/scripts"

echo "=== START ALL STAGES: $(date) ==="

if [[ ! -f "$BASE/stage1.done" ]]; then
    echo ">>> [Stage 1] WiSE-FT Curve + Point Prompt Audit: $(date)"
    python3 run_stage1_wise_and_points.py
    touch "$BASE/stage1.done"
fi

if [[ ! -f "$BASE/stage2.done" ]]; then
    echo ">>> [Stage 2] Domain-Aware MoE Router: $(date)"
    python3 run_stage2_domain_moe.py
    touch "$BASE/stage2.done"
fi

if [[ ! -f "$BASE/stage3.done" ]]; then
    echo ">>> [Stage 3] Label-Free Self-Distillation (E4-Distill): $(date)"
    python3 run_stage3_distill.py
    touch "$BASE/stage3.done"
fi

if [[ ! -f "$BASE/stage4.done" ]]; then
    echo ">>> [Stage 4] Conv-LoRA (ICLR 2024): $(date)"
    python3 run_stage4_conv_lora.py
    touch "$BASE/stage4.done"
fi

echo "=== ALL 4 STAGES COMPLETE: $(date) ==="
touch "$BASE/all_stages.done"
