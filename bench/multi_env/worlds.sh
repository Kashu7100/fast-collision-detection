#!/usr/bin/env bash
# Build a standalone benchmark. The regular library is neither rebuilt nor overwritten.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 1 || $# -gt 2 || ( $# == 2 && "$2" != --smoke ) ]]; then
    echo "usage: bash bench/multi_env/worlds.sh NEW_OUTPUT_DIR [--smoke]" >&2
    exit 2
fi
mkdir -- "$1"
dest=$(cd -- "$1" && pwd)
b="$dest/build"
mkdir "$b"
cuda=$(dirname "$(dirname "$(command -v nvcc)")")
export LD_LIBRARY_PATH="$cuda/lib64:${LD_LIBRARY_PATH:-}"
arch=(-arch="${FCD_CUDA_ARCH:-native}")
args=(-std=c++17 -O3 --use_fast_math --cudart shared -Xcompiler -fPIC,-fvisibility=hidden
      -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src)
objects=()
# worlds.cu embeds the engine implementation to inspect its private state. Compile
# st_knn.cu normally as well, for the direct and graph paths.
for src in core/src/{collision_mesh,fcd_core,meshlet_build}.cpp \
           cuda/src/{bvh8,grid_hash,meshlet_knn,directed_vt,st_knn}.cu; do
    obj="$b/$(basename "$src").o"
    nvcc "${args[@]}" "${arch[@]}" -c "$src" -o "$obj"
    objects+=("$obj")
done
nvcc "${args[@]}" "${arch[@]}" -Xcompiler -ffp-contract=off,-pthread \
    -c bench/multi_env/worlds.cu -o "$b/worlds.o"
binary="$b/worlds"
nvcc --cudart shared "${objects[@]}" "$b/worlds.o" -o "$binary"
unset CUDA_DEVICE_MAX_CONNECTIONS
if [[ ${2:-} == --smoke ]]; then
    "$binary" check 16 24 > "$dest/check-16.csv"
    "$binary" 32 64 2 > "$dest/run-32-64.csv"
    python3 -B bench/multi_env/analyze_worlds.py "$dest" --smoke
    exit 0
fi
echo 'state checks'
for side in 16 32 64; do
    length=130
    if [[ $side == 64 ]]; then length=24; fi
    echo "audit $side $length"
    "$binary" check "$side" "$length" > "$dest/check-$side.csv"
done
for n in 64 1024; do
    for side in 32 64; do
        echo "timing $side $n"
        "$binary" "$side" "$n" 4 > "$dest/run-$side-$n.csv"
    done
done
python3 -B bench/multi_env/analyze_worlds.py "$dest"
