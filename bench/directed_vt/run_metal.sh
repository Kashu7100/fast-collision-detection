#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${ROOT_DIR}/.build/directed-vt-metal"
mkdir -p "${BUILD_DIR}"

echo "[1/3] Building FastCollisionC (release)..." >&2
(cd "${ROOT_DIR}" && swift build -c release --product FastCollisionC) >&2

echo "[2/3] Compiling bench/directed_vt/metal_bench.cpp..." >&2
clang++ -std=c++17 -O3 -Wall -Wextra -Werror \
  -I"${ROOT_DIR}/include" \
  -I"${ROOT_DIR}/bench/directed_vt" \
  "${ROOT_DIR}/bench/directed_vt/metal_bench.cpp" \
  -L"${ROOT_DIR}/.build/release" -lFastCollisionC \
  -Wl,-rpath,"${ROOT_DIR}/.build/release" \
  -o "${BUILD_DIR}/metal_bench"

echo "[3/3] Running chunk and nearest checks & multi-world scaling benchmark..." >&2
"${BUILD_DIR}/metal_bench" --test-chunks >&2
"${BUILD_DIR}/metal_bench" --test-nearest >&2
"${BUILD_DIR}/metal_bench" "$@"
