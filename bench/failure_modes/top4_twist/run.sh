#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=bench/failure_modes/top4_twist
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
case "${1:-$(uname -s)}" in
  --cpu) flags=(-DCPU_ONLY) ;;
  Darwin)
    swift build -c release --product FastCollisionC >&2
    lib=$(swift build -c release --show-bin-path)
    cp -R "$lib/FastCollision_FastCollision.bundle" "$out/"
    flags=(-L"$lib" -lFastCollisionC "-Wl,-rpath,$lib") ;;
  Linux)
    unset FCD_ST_KNN_SLOTS FCD_CUDA_NEDO FCD_BVH_TOP_K FCD_ST_ABLATE FCD_ST_WING
    bash scripts/build_cuda.sh >&2
    lib="$PWD/.build/cuda"
    flags=(-L"$lib" -lFastCollisionCUDA "-Wl,-rpath,$lib") ;;
  *) echo "usage: bash $src/run.sh [--cpu]" >&2; exit 2 ;;
esac
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I. -Iinclude -Icore/include -Icore/src \
  -ISources/FastCollision/Resources "$src/twist.cpp" core/src/collision_mesh.cpp \
  "${flags[@]}" -o "$out/twist"
"$out/twist"
