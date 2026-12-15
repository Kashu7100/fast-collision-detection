#!/usr/bin/env bash
# Builds a copy of the Metal C library whose fcd_create also reads these settings from the
# environment, so one Python process can compare them on the same positions:
#   FCDK_ST_TOPK           st-knn and meshlet-knn slots (4 or 8; CollisionConfig.stTopK)
#   FCDK_BVH_TOPK          bvh8 slots (4...16; CollisionConfig.bvhTopK)
#   FCDK_MESHLET_SPATIAL   1 = opt-in Meshlet direct edge discovery (CollisionConfig.meshletSpatialDiscovery,
#                          #233/#241; implies high recall)
#   FCDK_BODY_FILTER       1 = same-body pairs only, 2 = cross-body pairs only (CollisionConfig.bodyFilter,
#                          #180; st-knn and meshlet-knn only), with
#   FCDK_BODY_SPLIT        vertices [0, n) are body 0 and the rest body 1
# The public C header exposes none of these on Metal. The copy lives in .build/crowded-slots;
# tracked sources, kernels and the public header are unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PKG="$ROOT/.build/crowded-slots"
rm -rf "$PKG"
mkdir -p "$PKG"
cp -R "$ROOT/Package.swift" "$ROOT/include" "$ROOT/core" "$ROOT/Sources" "$ROOT/Tests" "$PKG/"
C="$PKG/Sources/FastCollisionC/FastCollisionC.swift"
python3 - "$C" <<'PY'
import re
import sys
import textwrap
path = sys.argv[1]
src = open(path).read()
create = "guard let engine = try? FastCollisionEngine(device: device, mesh: mesh, config: cfg) else {"
matches = list(re.finditer(r"^([ \t]*)" + re.escape(create) + r"$", src, re.MULTILINE))
assert len(matches) == 1, "FastCollisionC.swift changed; update build_k.sh"
site = matches[0]
extra = (
    '    let env = ProcessInfo.processInfo.environment\n'
    '    if let k = env["FCDK_ST_TOPK"].flatMap(Int.init) { cfg.stTopK = k }\n'
    '    if let k = env["FCDK_BVH_TOPK"].flatMap(Int.init) { cfg.bvhTopK = k }\n'
    '    if env["FCDK_MESHLET_SPATIAL"] == "1" { cfg.meshletSpatialDiscovery = true }\n'
    '    var fcdkBodyIds: [UInt32]? = nil\n'
    '    if let f = env["FCDK_BODY_FILTER"].flatMap(Int32.init), let filter = CollisionBodyFilter(rawValue: f),\n'
    '       let split = env["FCDK_BODY_SPLIT"].flatMap(Int.init) {\n'
    '        cfg.bodyFilter = filter\n'
    '        fcdkBodyIds = (0..<Int(vertexCount)).map { $0 < split ? 0 : 1 }\n'
    '    }\n'
)
injection = textwrap.indent(textwrap.dedent(extra), site.group(1))
call = site.group(0).replace("config: cfg)", "config: cfg, bodyIds: fcdkBodyIds)")
src = src[:site.start()] + injection + call + src[site.end():]
open(path, "w").write(src)
PY
swift build -c release --package-path "$PKG" --product FastCollisionC >&2
echo "$PKG/.build/release/libFastCollisionC.dylib"
