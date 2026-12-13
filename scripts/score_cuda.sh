#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/build_cuda.sh >/dev/null
out_dir=.build/cuda
if [[ "${FCD_CUDA_NEDO:-0}" == 1 ]]; then
    out_dir=.build/cuda-nedo
    if [[ "${FCD_BVH_TOP_K:-16}" != 16 ]]; then
        out_dir="${out_dir}-bvh${FCD_BVH_TOP_K}"
    fi
fi
if [[ "${FCD_ST_KNN_SLOTS:-4}" == 8 ]]; then
    out_dir="${out_dir}-k8"
fi
"${out_dir}/fcd-bench-cuda" "$@"
