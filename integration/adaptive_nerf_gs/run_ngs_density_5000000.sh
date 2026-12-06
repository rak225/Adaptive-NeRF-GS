#!/bin/bash
set -eo pipefail

source ~/Adaptive-NeRF-GS/integration/adaptive_nerf_gs/activate_ngs.sh

SCENE="${1:?Specify dataset}"
GPUS="${2:?Specify GPU count}"

PY="$SCRATCH/ngs_environment/ngs-prebuilt/bin/python"

export DATA="$HOME/Adaptive-NeRF-GS/datasets/$SCENE"
export OMP_NUM_THREADS=1

RUN="$OUT/v2_${SCENE}_adaptive_noreset_cap5000000_30k_${GPUS}gpu"

if [ -e "$RUN/train.csv" ]; then
    echo "ERROR: Existing experiment found at $RUN"
    exit 1
fi

for FILE in cameras.bin images.bin points3D.bin; do
    test -f "$DATA/sparse/0/$FILE" || exit 1
done

test -d "$DATA/images_4" || exit 1

mkdir -p "$RUN"

echo "===== EXPERIMENT CONFIGURATION ====="
echo "Scene: $SCENE"
echo "GPUs: $GPUS"
echo "Dataset: $DATA"
echo "Output: $RUN"
echo "Job ID: $SLURM_JOB_ID"

nvidia-smi

"$PY" -c "
import torch
assert torch.cuda.device_count() >= $GPUS
for i in range($GPUS):
    print(i, torch.cuda.get_device_name(i))
"

echo "===== STARTING 30K TRAINING ====="

{
time "$PY" -u -m torch.distributed.run \
    --standalone --nproc-per-node="$GPUS" \
    train_v2.py \
    --data "$DATA" \
    --out "$RUN" \
    --mode adaptive \
    --encoding torchhash \
    --steps 30000 \
    --warmup 1000 \
    --exchange 10 \
    --grow-every 100 \
    --grow-count 16384 \
    --grow-stop 25000 --opacity-reset 0 \
    --initial 100000 \
    --capacity 5000000 \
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
