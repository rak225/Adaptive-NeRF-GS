#!/bin/bash
#SBATCH -J adaptive-ngs
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH -q regular
#SBATCH --ntasks-per-node=1
#SBATCH -c 32
#SBATCH -o adaptive-%j.log
set -euo pipefail
: "${DATA:?Set DATA to COLMAP scene directory}"
: "${OUT:?Set OUT to output directory}"
: "${GPUS:?Set GPUS to allocated GPU count}"
export OMP_NUM_THREADS=4
# Activate your working Nerfstudio CUDA environment before sbatch.
srun --ntasks=1 --gpus-per-task="$GPUS" torchrun --standalone --nproc-per-node="$GPUS" train.py --data "$DATA" --out "$OUT" "$@"
