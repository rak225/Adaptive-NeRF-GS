#!/bin/bash
set -eo pipefail

source ~/activate_ngs.sh

GPUS="${1:?Specify number of GPUs}"
PY="$SCRATCH/ngs_environment/ngs-prebuilt/bin/python"

export OMP_NUM_THREADS=1

RUN="$OUT/v2_${GPUS}gpu_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"

echo "===== GPU VALIDATION ====="

"$PY" -c "
import torch
assert torch.cuda.device_count() >= $GPUS
for i in range($GPUS):
    print(i, torch.cuda.get_device_name(i))
"

echo "===== ${GPUS}-GPU SMOKE TEST ====="

"$PY" -u -m torch.distributed.run \
    --standalone --nproc-per-node="$GPUS" \
    train_v2.py \
    --data "$DATA" \
    --out "$RUN/smoke" \
    --mode adaptive \
    --encoding torchhash \
    --steps 100 \
    --warmup 20 \
    --exchange 10 \
    --grow-every 20 \
    --grow-count 256 \
    --grow-stop 100 \
    --initial 2000 \
    --capacity 12000 \
    --rays 512 \
    --proposal 32 \
    --samples 32 \
    --sh-interval 20 \
    --eval-views 2 \
    --eval-train-views 1 \
    --eval-every 100 \
    --save-every 100 \
    --log-every 20 \
    2>&1 | tee "$RUN/smoke.log"

echo "===== ${GPUS}-GPU QUALITY EXPERIMENT ====="

{
time "$PY" -u -m torch.distributed.run \
    --standalone --nproc-per-node="$GPUS" \
    train_v2.py \
    --data "$DATA" \
    --out "$RUN/bicycle_adaptive_10k" \
    --mode adaptive \
    --encoding torchhash \
    --steps 10000 \
    --warmup 1000 \
    --exchange 10 \
    --grow-every 100 \
    --grow-count 2048 \
    --grow-stop 8000 \
    --initial 100000 \
    --capacity 500000 \
    --rays 4096 \
    --proposal 64 \
    --samples 64 \
    --adaptive-fraction 0.4 \
    --nerf-growth-ratio 0.25 \
    --confidence 0.45 \
    --eval-views 4 \
    --full-final-eval \
    --eval-train-views 2 \
    --eval-every 2500 \
    --save-every 2500 \
    --log-every 100
} 2>&1 | tee "$RUN/training.log"

