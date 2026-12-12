#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT}/.build/within-body-pinch"
BIN="${OUT_DIR}/within_body_pinch"

mkdir -p "${OUT_DIR}"

"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror \
    -I"${ROOT}/include" \
    -I"${ROOT}/core/include" \
    -I"${ROOT}/core/src" \
    -I"${ROOT}/cuda/bench" \
    "${ROOT}/bench/within_body_pinch/main.cpp" \
    "${ROOT}/core/src/collision_mesh.cpp" \
    -o "${BIN}"

exec "${BIN}" "$@"
