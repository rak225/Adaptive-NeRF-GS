#!/bin/bash
#SBATCH --job-name=nerf_depth
#SBATCH --account=m4431_g
#SBATCH --partition=gpu_ss11
#SBATCH --constraint=gpu
#SBATCH --qos=gpu_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=nerf_depth_%A_%a.out
#SBATCH --error=nerf_depth_%A_%a.err

set -euo pipefail

cd /pscratch/sd/r/rkapse/adaptive-nerf-gs

module load conda
conda activate adaptive-nerf

SCENES=(garden bicycle kitchen room)
CONFIGS=(
"outputs/nerfacto_10000/garden_10000/nerfacto/2026-11-01_060018/config.yml"
"outputs/nerfacto_bicycle_2x/bicycle_2x/nerfacto/bicycle_2x_finetune/config.yml"
"outputs/nerfacto_kitchen/kitchen_12500/nerfacto/kitchen_run/config.yml"
"outputs/nerfacto_room/room_12500/nerfacto/room_training/config.yml"
)

SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "Scene: $SCENE"
echo "Config: $CONFIG"
echo "Start: $(date)"

ns-render dataset \
    --load-config "$CONFIG" \
    --output-path "results/depth_exports/$SCENE" \
    --rendered-output-names raw-depth \
    --split train

echo "Completed: $SCENE at $(date)"
