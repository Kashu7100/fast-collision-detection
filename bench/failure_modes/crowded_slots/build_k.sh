#!/usr/bin/env bash
# Builds a copy of the Metal C library whose fcd_create also reads the slot count from the
# environment, so one Python process can compare K = 4, 8 and 16 on the same positions.
#   FCDK_ST_TOPK   st-knn and meshlet-knn slots (4 or 8; CollisionConfig.stTopK)
#   FCDK_BVH_TOPK  bvh8 slots (4...16; CollisionConfig.bvhTopK)
# The copy lives in .build/crowded-slots; tracked sources, kernels and the public header are unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PKG="$ROOT/.build/crowded-slots"
rm -rf "$PKG"
mkdir -p "$PKG"
cp -R "$ROOT/Package.swift" "$ROOT/include" "$ROOT/core" "$ROOT/Sources" "$ROOT/Tests" "$PKG/"
C="$PKG/Sources/FastCollisionC/FastCollisionC.swift"
python3 - "$C" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
anchor = "        cfg.meshletHighRecall = c.meshlet_high_recall != 0\n    }\n"
assert src.count(anchor) == 1, "FastCollisionC.swift changed; update build_k.sh"
extra = (
    '    let env = ProcessInfo.processInfo.environment\n'
    '    if let k = env["FCDK_ST_TOPK"].flatMap(Int.init) { cfg.stTopK = k }\n'
    '    if let k = env["FCDK_BVH_TOPK"].flatMap(Int.init) { cfg.bvhTopK = k }\n'
)
open(path, "w").write(src.replace(anchor, anchor + extra))
PY
swift build -c release --package-path "$PKG" --product FastCollisionC >&2
echo "$PKG/.build/release/libFastCollisionC.dylib"
