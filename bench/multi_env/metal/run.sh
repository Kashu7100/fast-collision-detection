#!/usr/bin/env bash
# Metal counterpart of bench/multi_env/run.sh (#151, #152). Standalone: builds a scratch SwiftPM
# package under $TMPDIR that depends on this checkout's FastCollision library by path and compiles
# bench/scenes.hpp through a small C shim, so meshes and frames come from the same source as CUDA.
# Nothing in Sources/, core/ or Package.swift changes.
#
#   bash bench/multi_env/metal/run.sh > sweep.csv               # 1-256 worlds, 1 and min(worlds, 8) queues
#   python3 bench/multi_env/summarize.py sweep.csv              # same validator and table as CUDA
#   bash bench/multi_env/metal/run.sh hash 32 256 8 [--variant cb-per-world --extra x.csv ...]
#   bash bench/multi_env/metal/run.sh --build-only
#
# Environment: MEV_BUILD (scratch package, default $TMPDIR/fcd_multi_env_metal; kept between runs;
# MEV_SKIP_BUILD=1 reuses an existing binary),
# MEV_PREHEAT_MS (default 3000): untimed batches before each sweep point, so Apple GPU clocks reach
# steady state first (see README). MEV_EXTRA=path appends host/GPU splits for every sweep row, MEV_GATE_PCT (default 25) and
# MEV_GATE_SECS (default 10): before each point, wait while any process matches the extended regex
# MEV_GATE_PROCS (other GPU benchmarks; polled every 60 s), then until `ioreg` GPU utilization stays
# below MEV_GATE_PCT for MEV_GATE_SECS seconds (MEV_GATE_SECS=0 disables the gate). While a point
# runs, 1 s samples that see MEV_GATE_PROCS or MEV_WATCH_PROCS (light GPU users that are not
# waited for) are counted separately in the stderr log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
BUILD="${MEV_BUILD:-${TMPDIR:-/tmp}/fcd_multi_env_metal}"
BIN="$BUILD/.build/release/multi-env-metal"
GATE_PCT="${MEV_GATE_PCT:-25}"
GATE_SECS="${MEV_GATE_SECS:-10}"
GATE_PROCS="${MEV_GATE_PROCS:-fcd-bench|xctest|swift-test|scripts/score.sh|scripts/score_cuda.sh}"
# Logged per point but not waited for (light GPU users that are not timing anything).
WATCH_PROCS="${MEV_WATCH_PROCS:-}"

build() {
    mkdir -p "$BUILD/src" "$BUILD/scenes/include"
    cp "$HERE"/src/*.swift "$BUILD/src/"
    cp "$HERE/scenes/mev_scenes.cpp" "$BUILD/scenes/"
    cp "$HERE/scenes/include/mev_scenes.h" "$BUILD/scenes/include/"
    cp "$ROOT/bench/scenes.hpp" "$BUILD/scenes/"
    # SwiftPM names a path dependency after its directory.
    local ident
    ident="$(basename "$ROOT")"
    cat > "$BUILD/Package.swift" <<EOF
// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "multi-env-metal",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "$ROOT")],
    targets: [
        // bench/scenes.hpp asks for -ffp-contract=off when comparing frames across compilers.
        .target(name: "MevScenes", path: "scenes", cxxSettings: [.unsafeFlags(["-ffp-contract=off"])]),
        .executableTarget(
            name: "multi-env-metal",
            dependencies: [.product(name: "FastCollision", package: "$ident"), "MevScenes"],
            path: "src"
        ),
    ],
    cxxLanguageStandard: .cxx17
)
EOF
    swift build -c release --package-path "$BUILD" --product multi-env-metal >&2
}

# True while a non-shell process matches the pattern. Shell wrappers that merely mention a
# benchmark (e.g. another session's wait loop) don't count. With `exe`, the executable path itself
# must match, so a log grep or a container CLI whose arguments name a benchmark doesn't count either.
running() {
    local p c
    for p in $(pgrep -f "$1"); do
        c="$(ps -o comm= -p "$p" 2>/dev/null || true)"
        case "$c" in ""|*zsh|*bash|*/sh|sh|sleep|*/sleep) continue ;; esac
        if [[ "${2:-}" != exe || "$c" =~ $1 ]]; then return 0; fi
    done
    return 1
}

gate() {
    (( GATE_SECS > 0 )) || return 0
    local quiet=0 u
    while :; do
        # Other GPU benchmarks on this machine: wait for them rather than share the GPU.
        while running "$GATE_PROCS" exe; do
            echo "gate: waiting for another GPU benchmark $(date +%T)" >&2
            sleep 60
        done
        quiet=0
        while (( quiet < GATE_SECS )); do
            u="$(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | grep -o '[0-9]*$' || echo 100)"
            if (( u < GATE_PCT )); then quiet=$((quiet + 2)); else quiet=0; fi
            sleep 2
        done
        running "$GATE_PROCS" exe || return 0
    done
}

# Runs one point. Logs to stderr how many 1 s samples saw another GPU benchmark (contended) or a
# watched light GPU user (light) meanwhile, so affected rows can be discarded or rerun.
point() {
    gate
    local flag start
    flag="$(mktemp "${TMPDIR:-/tmp}/mev_contended.XXXXXX")"
    start="$(date +%T)"
    "$BIN" "$@" &
    local pid=$!
    ( while kill -0 "$pid" 2>/dev/null; do
          running "$GATE_PROCS" exe && echo c >> "$flag"
          [[ -n "$WATCH_PROCS" ]] && running "$WATCH_PROCS" && echo l >> "$flag"
          sleep 1
      done ) &
    local watcher=$!
    local rc=0
    wait "$pid" || rc=$?
    wait "$watcher" 2>/dev/null || true
    echo "point $* contended_samples=$(grep -c c "$flag") light_samples=$(grep -c l "$flag") rc=$rc $start-$(date +%T)" >&2
    rm -f "$flag"
    return "$rc"
}

if [[ "${1:-}" == "--build-only" ]]; then
    build
    echo "built $BIN" >&2
    exit 0
fi
[[ -n "${MEV_SKIP_BUILD:-}" && -x "$BIN" ]] || build
cd "$ROOT"
echo 'mode,vertices,worlds,streams,min_ms,batch_ms,max_ms,ms_per_world,world_steps_per_s,created_mib,peak_sampled_mib,mib_per_world,mean_vt,mean_ee'
if (( $# )); then
    point "$@"
    exit
fi
extra=(--preheat-ms "${MEV_PREHEAT_MS:-3000}")
[[ -n "${MEV_EXTRA:-}" ]] && extra+=(--extra "$MEV_EXTRA")
for n in 32 64; do
    for worlds in 1 4 16 64 256; do
        for mode in hash fast meshlet bvh amort grid; do
            point "$mode" "$n" "$worlds" 1 "${extra[@]}"
            if (( worlds > 1 )); then
                point "$mode" "$n" "$worlds" "$((worlds < 8 ? worlds : 8))" "${extra[@]}"
            fi
        done
    done
done
