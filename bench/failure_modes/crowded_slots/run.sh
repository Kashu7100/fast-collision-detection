#!/usr/bin/env bash
# Reproduces every number in README.md on an Apple GPU (about 30 minutes on an M5). Rewrites
# crowded_slots.png, trace.csv and trace_split.txt next to this script.
#   bash bench/failure_modes/crowded_slots/run.sh [python]     # default python3; needs newton 1.8.0, warp-lang 1.20.0
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${1:-python3}"
HERE=bench/failure_modes/crowded_slots
OUT="${OUT:-.build/crowded-slots-out}"  # recordings and results; .build/ is ignored by git
SIM="$PY $HERE/crowded_slots.py"
bash "$HERE/build_k.sh" >/dev/null
c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iinclude -Icore/include -Icore/src \
    "$HERE/score.cpp" core/src/collision_mesh.cpp -o .build/crowded-slots/score
rm -rf "$OUT" && mkdir -p "$OUT"

# 1. Same positions through the first crossing: record every search of frame 0 and score it.
#    split-X:4 runs X twice, four same-sheet slots plus four other-sheet slots (#180).
$SIM --frames 1 --record --out "$OUT/trace" --arm bvh8:4 bvh8:8 bvh8:16 grid-hash hash-s1:4 hash-s1:8 \
    hash-s2:4 hash-s2:8 meshlet:4 meshlet:8 meshlet-spatial:4 meshlet-spatial:8 \
    split-hash-s1:4 split-hash-s2:4 split-meshlet:4 >/dev/null
for f in "$OUT"/trace/*.npz; do $PY "$HERE/score.py" "$f" > "${f%.npz}.csv"; done
$PY "$HERE/trace.py" "$OUT/trace" bvh8k4 6 | tee "$OUT/trace/split.txt"
$PY "$HERE/verify.py" "$OUT/trace/bvh8k4.npz" > "$OUT/trace/verify_bvh8k4.txt"
$PY "$HERE/reuse.py" "$OUT/trace/bvh8k4.npz" | tee "$OUT/trace/reuse.txt"

# 2. Closed loop, three frames: three repeats per detector, nine for STNC-Hash (it varies from run to run).
HASH="hash-s1:4 hash-s1:8 hash-s2:4 hash-s2:8 split-hash-s1:4 split-hash-s2:4"
for r in 0 1 2 3 4 5 6 7 8; do
    if [ "$r" -lt 3 ]; then
        $SIM --frames 3 --tag "r$r" --out "$OUT/loop" --arm bvh8:4 bvh8:8 bvh8:16 grid-hash $HASH \
            meshlet:4 meshlet:8 meshlet-high:4 meshlet-high:8 meshlet-spatial:4 meshlet-spatial:8 \
            split-meshlet:4 split-meshlet-high:4 none >/dev/null
        $SIM --frames 3 --tag "r$r" --out "$OUT/loop" --arm newton --rows 512 >/dev/null
    else
        $SIM --frames 3 --tag "r$r" --out "$OUT/loop" --arm $HASH >/dev/null
    fi
done
$SIM --frames 3 --out "$OUT/rows128" --arm newton >/dev/null  # why the reference uses 512 rows

# 3. Boundaries: starting height (phase), edge length, speed, sheet size, and the fine-crumple mesh.
for g in 0.0116 0.0117 0.0118 0.0119 0.0120 0.0121 0.0122 0.0123 0.0124 0.0125 0.0126 0.0127 0.0128 0.0129; do
    $SIM --frames 1 --gap0 $g --record --tag "g$g-" --out "$OUT/phase" --arm bvh8:4 bvh8:8 >/dev/null
done
for h in 0.0026 0.0027 0.0028 0.0029; do
    for g in 0.0100 0.0108 0.0116 0.0120 0.0124 0.0128; do
        $SIM --frames 2 --h $h --gap0 $g --out "$OUT/spacing" --arm bvh8:4 >/dev/null
    done
done
for v in 1.0 1.2 1.4 1.6; do
    for g in 0.0100 0.0105 0.0110 0.0115 0.0120 0.0125; do
        $SIM --frames 3 --v0 $v --gap0 $g --out "$OUT/speed" --arm bvh8:4 >/dev/null
    done
done
for n in 8 9 10; do  # smallest sheets
    $SIM --frames 3 --n $n --out "$OUT/size" --arm bvh8:4 bvh8:8 >/dev/null
done
for g in 0.0100 0.0104 0.0108 0.0112 0.0116 0.0120 0.0124 0.0128 0.0132; do
    $SIM --frames 2 --mesh right --h 0.0033519553 --gap0 $g --out "$OUT/right" --arm bvh8:4 bvh8:8 >/dev/null
done
$PY "$HERE/plot.py" "$OUT/phase"
$PY "$HERE/summarize.py" "$OUT"
