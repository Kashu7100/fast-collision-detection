#!/usr/bin/env bash
# CUDA st-knn operator ablation (RFC #114 §2, paper Sec. 6): builds one library per variant with
# scripts/build_cuda.sh (FCD_ST_ABLATE / FCD_ST_WING), runs the Suite v3 scoreboard for
# `st-knn (hash s=2)` and `st-knn (fast, s=6)` in interleaved rounds (the variant order rotates
# every round), and prints the table. Variant `full` is the default build and the reference row.
#
#   bench/ablation/run_ablation_cuda.sh [--rounds N] [--variants full,jfa,wing0,...] [--out DIR] [--device D]
set -euo pipefail
cd "$(dirname "$0")/../.."

ROUNDS=5
VARIANTS="full,temporal,reverse,jfa,vt-ee,cfl,reservoir,wide-face,wide-scan,remap,wing0,wing1,wing2,wing3,wing4,temporal+reverse+jfa"
OUT=".build/st-ablation"
DEVICE_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rounds) ROUNDS="${2:?--rounds needs a value}"; shift 2 ;;
        --variants) VARIANTS="${2:?--variants needs a value}"; shift 2 ;;
        --out) OUT="${2:?--out needs a value}"; shift 2 ;;
        --device) DEVICE_ARGS=(--device "${2:?--device needs a value}"); shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || { echo "--rounds must be a positive integer" >&2; exit 2; }
if [[ "${FCD_CUDA_NEDO:-0}" == 1 ]]; then
    echo "run the ablation without FCD_CUDA_NEDO" >&2
    exit 2
fi

# A variant is `full` or operators joined by `+`, optionally ending in `+wingN` (e.g. `jfa+wing0`).
IFS=',' read -r -a VARS <<< "$VARIANTS"
declare -A BIN
for v in "${VARS[@]}"; do
    [[ -z "${BIN[$v]:-}" ]] || { echo "variant listed twice: $v" >&2; exit 2; }
    echo "building $v ..." >&2
    if [[ "$v" == full ]]; then
        env -u FCD_ST_ABLATE -u FCD_ST_WING bash scripts/build_cuda.sh >/dev/null
        BIN[$v]=".build/cuda/fcd-bench-cuda"
        continue
    fi
    ops="${v%%wing[0-4]}"
    ops="${ops%+}"
    wing="${v#"$ops"}"
    wing="${wing#+}"
    build_env=(env -u FCD_ST_ABLATE -u FCD_ST_WING)
    [[ -n "$ops" ]] && build_env+=(FCD_ST_ABLATE="${ops//+/,}")
    [[ -n "$wing" ]] && build_env+=(FCD_ST_WING="${wing#wing}")
    "${build_env[@]}" bash scripts/build_cuda.sh >/dev/null
    BIN[$v]=".build/cuda-ablate-$v/fcd-bench-cuda"
    [[ -x "${BIN[$v]}" ]] || { echo "no build at ${BIN[$v]} (list operators before wingN)" >&2; exit 2; }
done

mkdir -p "$OUT"
N=${#VARS[@]}
for ((r = 1; r <= ROUNDS; ++r)); do
    for ((i = 0; i < N; ++i)); do
        v="${VARS[$(((i + r - 1) % N))]}"
        echo "round $r/$ROUNDS: $v" >&2
        "${BIN[$v]}" --device-only "${DEVICE_ARGS[@]}" --only "st-knn (hash s=2)" --only "st-knn (fast, s=6)" \
            --json "$OUT/$v.r$r.json" >/dev/null
    done
done

python3 bench/ablation/table.py --rounds "$ROUNDS" "$OUT" "${VARS[@]}"
