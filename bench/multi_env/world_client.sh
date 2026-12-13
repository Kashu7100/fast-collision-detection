#!/usr/bin/env bash
# Link and run the external caller against the experimental shared library.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/cuda-st-worlds
test -f "$out/libFastCollisionCUDA.so"
nvcc -std=c++17 -O3 --cudart shared -Xcompiler -ffp-contract=off \
    -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src \
    bench/multi_env/world_client.cpp core/src/collision_mesh.cpp \
    -L"$out" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA -o "$out/world-client"
# A default build may be present earlier in the caller's search path.
LD_LIBRARY_PATH="$PWD/$out:${LD_LIBRARY_PATH:-}" "$out/world-client"
