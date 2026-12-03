export NGS_ENV="$SCRATCH/ngs_environment/ngs-prebuilt"
export PATH="$NGS_ENV/bin:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONPATH

export DATA="$HOME/Adaptive-NeRF-GS/datasets/bicycle"
export OUT="$SCRATCH/adaptive_ngs"

cd "$HOME/Adaptive-NeRF-GS/integration/adaptive_nerf_gs"
