#!/bin/bash
set -eo pipefail

if [ -f "$HOME/activate_ngs.sh" ]; then
    source "$HOME/activate_ngs.sh"
else
    source "$HOME/Adaptive-NeRF-GS/integration/adaptive_nerf_gs/activate_ngs.sh"
fi

cd ~/Adaptive-NeRF-GS/integration/adaptive_nerf_gs

SCENE="${1:-bicycle}"

PY="$SCRATCH/ngs_environment/ngs-prebuilt/bin/python"
DATA="$HOME/Adaptive-NeRF-GS/datasets/$SCENE"
RUN="$SCRATCH/adaptive_ngs/v3_${SCENE}_pre30k_joint30k_1gpu"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -e "$RUN" ]; then
    echo "ERROR: Output directory already exists: $RUN"
    exit 1
fi

mkdir -p "$RUN"

nvidia-smi

nvidia-smi \
    --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv -l 10 \
    > "$RUN/gpu_utilization.csv" &

MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

{
time "$PY" -u train_v3.py \
    --data "$DATA" \
    --out "$RUN" \
    --pretrain-steps 30000 \
    --pretrain-rays 8192 \
    --initial 1000000 \
    --capacity 5000000 \
    --steps 30000 \
    --rays 4096 \
    --hash-levels 16 \
    --hash-log2-size 17 \
    --width 128 \
    --proposal 64 \
    --samples 64 \
    --edge-fraction 0.8 \
    --decode-chunk 16384 \
    --eval-chunk 1024 \
    --eval-views 4 \
    --full-final-eval \
    --grow-start 500 \
    --grow-stop 15000 \
    --grow-every 100 \
    --grow-count 32768 \
    --grow-grad 0.0002 \
    --nerf-add 200 \
    --eval-every 5000 \
    --save-every 5000 \
    --log-every 100 \
    --seed 42
} 2>&1 | tee "$RUN/training.log"

echo "===== V3 EXPERIMENT COMPLETE ====="
