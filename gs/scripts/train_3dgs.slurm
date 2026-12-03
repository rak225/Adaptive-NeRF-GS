#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J 3dgs
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

SCENE="${1:?Provide a scene name}"
ITERATIONS="${2:-30000}"

ROOT="$SCRATCH/adaptive-nerf-gs"
PYTHON="$ROOT/envs/gs310/bin/python"
DATA="$ROOT/datasets/$SCENE"
OUT="$ROOT/outputs/${SCENE}_${ITERATIONS}_final"

cd "$ROOT/gaussian-splatting"

echo "Scene: $SCENE"
echo "Iterations: $ITERATIONS"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

# Verify CUDA environment
"$PYTHON" -u -c "
import torch
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0))
import diff_gaussian_rasterization
import simple_knn._C
import fused_ssim
print('All CUDA extensions imported successfully')
"

mkdir -p "$OUT"

# Record GPU memory and utilization
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv -l 1 > "$OUT/gpu_usage.csv" &

MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

# Train original 3DGS
/usr/bin/time -v -o "$OUT/training_time.txt" \
"$PYTHON" -u train.py \
    -s "$DATA" \
    -m "$OUT" \
    -i images_4 \
    --resolution 1 \
    --eval \
    --iterations "$ITERATIONS" \
    --test_iterations 1000 7000 12500 "$ITERATIONS" \
    --save_iterations 1000 7000 12500 "$ITERATIONS" \
    --data_device cpu

# Render held-out test views
/usr/bin/time -v -o "$OUT/render_time.txt" \
"$PYTHON" -u render.py \
    -m "$OUT" \
    --iteration "$ITERATIONS" \
    --skip_train

# Evaluate reconstruction quality
"$PYTHON" -u metrics.py -m "$OUT"

# Record representation size
du -h "$OUT/point_cloud/iteration_$ITERATIONS/point_cloud.ply" \
    > "$OUT/model_size.txt"

echo "Completed: $(date)"
