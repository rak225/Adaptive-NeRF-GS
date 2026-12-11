#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J gs_sparse
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

SCENE="${1:?Provide scene name}"
PERCENT="${2:?Provide training percentage}"
ITERATIONS="${3:-30000}"

ROOT="$SCRATCH/adaptive-nerf-gs"
PYTHON="$ROOT/envs/gs310/bin/python"
DATA="$ROOT/datasets/$SCENE"
OUT="$ROOT/outputs/${SCENE}_${ITERATIONS}_sparse${PERCENT}"

if [[ -e "$OUT" ]]; then
    echo "Output already exists: $OUT"
    exit 1
fi

mkdir -p "$OUT"

export GS_TRAIN_FRACTION=$("$PYTHON" -c "print($PERCENT / 100)")
export GS_SUBSET_SEED=42
export GS_SUBSET_MANIFEST="$OUT/subset.json"

cd "$ROOT/gaussian-splatting"

echo "Scene: $SCENE"
echo "Training percentage: $PERCENT"
echo "Iterations: $ITERATIONS"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

"$PYTHON" -u -c "
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
import diff_gaussian_rasterization
import simple_knn._C
import fused_ssim
"

nvidia-smi \
    --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv -l 1 > "$OUT/gpu_usage.csv" &

MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

/usr/bin/time -v -o "$OUT/training_time.txt" \
"$PYTHON" -u train.py \
    --disable_viewer \
    -s "$DATA" \
    -m "$OUT" \
    -i images_4 \
    --resolution 1 \
    --eval \
    --iterations "$ITERATIONS" \
    --test_iterations "$ITERATIONS" \
    --save_iterations "$ITERATIONS" \
    --data_device cpu

/usr/bin/time -v -o "$OUT/render_time.txt" \
"$PYTHON" -u render.py \
    -m "$OUT" \
    --iteration "$ITERATIONS" \
    --skip_train

"$PYTHON" -u metrics.py -m "$OUT"

stat -c %s \
    "$OUT/point_cloud/iteration_$ITERATIONS/point_cloud.ply" \
    > "$OUT/model_size_bytes.txt"

echo "Completed: $(date)"
