#!/bin/bash
set -eo pipefail

# Activate existing working environment
if [ -f "$HOME/activate_ngs.sh" ]; then
    source "$HOME/activate_ngs.sh"
else
    source "$HOME/Adaptive-NeRF-GS/integration/adaptive_nerf_gs/activate_ngs.sh"
fi

cd "$HOME/Adaptive-NeRF-GS/integration/adaptive_nerf_gs"

SCENE="${1:?Specify scene}"
MODE="${2:?Specify mode}"
GPUS="${3:?Specify GPUs}"
STEPS="${4:?Specify iterations}"
GRAD="${5:?Specify growth threshold}"
TAG="${6:?Specify experiment tag}"

PY="$SCRATCH/ngs_environment/ngs-prebuilt/bin/python"
DATA="$HOME/Adaptive-NeRF-GS/datasets/$SCENE"
OUT="$SCRATCH/adaptive_ngs"

RUN="$OUT/v2_${SCENE}_${MODE}_noreset_cap5000000_${TAG}_${GPUS}gpu"

export OMP_NUM_THREADS=1

if [ -e "$RUN/train.csv" ]; then
    echo "ERROR: Existing experiment at $RUN"
    exit 1
fi

mkdir -p "$RUN"

echo "===== EXPERIMENT CONFIGURATION ====="
echo "Scene: $SCENE"
echo "Mode: $MODE"
echo "GPUs: $GPUS"
echo "Iterations: $STEPS"
echo "Capacity: 5000000"
echo "Growth count: 16384"
echo "Growth threshold: $GRAD"
echo "Opacity reset: disabled"
echo "Output: $RUN"

nvidia-smi

"$PY" -c "import torch; assert torch.cuda.device_count() >= $GPUS"

# Record GPU utilization and memory during training
nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    -l 5 > "$RUN/gpu_utilization.csv" &

MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

echo "===== STARTING TRAINING ====="

{
time "$PY" -u -m torch.distributed.run \
    --standalone \
    --nproc-per-node="$GPUS" \
    train_v2.py \
    --data "$DATA" \
    --out "$RUN" \
    --mode "$MODE" \
    --encoding torchhash \
    --steps "$STEPS" \
    --warmup 1000 \
    --exchange 10 \
    --grow-every 100 \
    --grow-count 16384 \
    --grow-grad "$GRAD" \
    --grow-stop 25000 \
    --initial 100000 \
    --capacity 5000000 \
    --opacity-reset 0 \
    --rays 4096 \
    --proposal 64 \
    --samples 64 \
    --adaptive-fraction 0.4 \
    --nerf-growth-ratio 0.25 \
    --confidence 0.45 \
    --eval-views 4 \
    --full-final-eval \
    --eval-train-views 0 \
    --eval-every 5000 \
    --save-every 5000 \
    --log-every 100 \
    --seed 42
} 2>&1 | tee "$RUN/training.log"

echo "===== EXPERIMENT COMPLETE ====="

