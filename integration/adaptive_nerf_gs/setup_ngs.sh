module load gcc-native/13.2
module load pytorch/2.13.0
module load cudatoolkit/13.0

source ~/.venvs/adaptive-ngs/bin/activate

export CC=/opt/cray/pe/gcc-native/13/bin/gcc
export CXX=/opt/cray/pe/gcc-native/13/bin/g++
export CUDAHOSTCXX="$CXX"
export TCNN_CUDA_ARCHITECTURES=80
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=4
export CCACHE_DISABLE=1

export DATA="$HOME/Adaptive-NeRF-GS/datasets/bicycle"
export OUT="$SCRATCH/adaptive_ngs"

mkdir -p "$OUT"

cd ~/Adaptive-NeRF-GS/integration/adaptive_nerf_gs

echo "Adaptive NeRF-GS environment ready"
