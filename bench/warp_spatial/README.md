# Which misses can wider lists fix?

This supplement compares Warp detectors on a single Tesla T4, Warp 1.20.0 and
Python 3.12.3. The detector source is pinned to
[7e39d8e](https://github.com/hayashikoichi/fast-collision-detection/tree/7e39d8ec229d3d4b4cff042e5c8ad9406454ade2)
from [#254](https://github.com/LuckyIYI/fast-collision-detection/pull/254).
The paper branch contains the evidence independently of that implementation.

## Two controls for a missing pair

[probe.py](probe.py) ports the prescribed poses and one-step normal release in
[the closing-fold experiment](../failure_modes/meshlet_closing_fold/README.md)
to Warp. See [Scene.swift](../failure_modes/meshlet_closing_fold/Scene.swift)
for the inputs and the original CPU analysis for the rank and filter controls.
These small diagnostics are outside Suite v3. We reuse the geometric argument
and count distinct returned target IDs directly.

| Warp configuration | Slow approach at step 5, VT / EE | Fast approach at step 5, VT / EE | Return at step 8, VT / EE | Face 72 at vertex 24, K=4 / K=8 |
|---|---:|---:|---:|---:|
| Default Meshlet, stride 6 | 0 / 0 | 6 / 9 | 0 / 0 | absent / present |
| Default Meshlet, stride 1 | 6 / 9 | 6 / 9 | 6 / 9 | absent / present |
| High-recall Meshlet | 6 / 9 | 6 / 9 | 6 / 9 | absent / present |
| Spatial Meshlet | 6 / 9 | 6 / 9 | 6 / 9 | absent / present |
| Warp BVH8 | 6 / 9 | 6 / 9 | 6 / 9 | absent / present |

- **Arrival.** Both widths give the same first three columns. The two triangles
  start at 1.04 radii for steps 0–3. The slow and fast closing speeds per wing
  are 0.22 and 0.24 radii per step. After two updates the default cumulative
  trigger is still off at 0.44 radii and on at 0.48. With stride one as the
  only setting change, all 15 pairs arrive at step 4 even in the slower case.
  High recall also succeeds. Its VT search runs even when the refresh flag
  is zero. This fixture cannot isolate a unique benefit of spatial EE discovery.
- **Time window.** On return at step 7, default Meshlet has 6 / 9 hits in
  the trailing three samples and zero current hits. At step 8 both counts
  are zero. For the slow and return cases the one-step release gives −2.10 mm
  with default Meshlet and +0.15 mm for the other four modes. As in the source
  experiment, any upper vertex paired with face 0 enforces the clearance.
  EE hits are counted separately. Poses remain prescribed throughout.
- **Capacity.** Four eligible same-sheet faces (16, 28, 43, 55) lie closer
  than the opposing face at 4 mm. At K=4 all slots are occupied on the very
  first search, including with stride one and BVH8. Widening the list lets
  every method return the fifth-ranked face. A single target says little
  about agreement on the remaining slots.

[trace.csv](trace.csv) gives step indices from zero, gap in radii, current
and trailing-three hit counts, the separate release prediction in mm, the
grid query IDs and the Meshlet refresh flag. Blank cells are inapplicable.
These controls do not measure long-horizon penetration or solver stability.

## Cost of the opt-in path at matched K

Run `python3 bench/warp_spatial/summarize.py` from the repository root.
Only the standard library is needed. It checks the controls, score coverage,
sample counts and order reversal, then prints each scene and its omission test.

| K | Spatial ms | BVH8 ms | Time reduction [95% interval] | Lower mean | Worst reduction after omitting one scene |
|---|---:|---:|---:|---:|---:|
| 4 | 13.237 | 13.347 | 0.82% [0.69, 0.96] | 5/13 | −0.91% without 32K Two-Layer Shear |
| 8 | 14.067 | 15.724 | 10.54% [10.45, 10.64] | 13/13 | 9.46% without 10K Unstructured Fold |

A [repeat](repeat.jsonl) using the packaged replay script on the same GPU
gave 13.217 vs 13.324 ms at K=4 (0.80%, 5/13) and 14.054 vs 15.688 ms at
K=8 (10.42%, 13/13). Omitting 32K Two-Layer Shear again reverses K=4 to
a 0.99% slowdown. The smallest K=8 reduction after one omission was 9.34%.
We report these runs separately. The paper uses the original run and both
use the same separate oracle scores.

[timing.jsonl](timing.jsonl) preserves the original execution order within
each samples object. L is the earlier spatial revision bb46453, final is
7e39d8e and V is Warp BVH8. Only final and V enter the table. Before timing,
the two spatial revisions were compared for pair order within each owner,
history and refresh state across 380 frames per K. The matched field is
that frame count per scene. It does not imply identical output to BVH8.

Each detector processes every frame with its own internal refresh policy.
We use CUDA events around graph replay after five warm-up replays, exclude
the first five frames of each trajectory, take the median of three GPU
ms/step samples, sum 13 scenes by round index and average 20 rounds.
Scenes were run in blocks. Consecutive rounds within a scene reverse the
three methods. A positive reduction is 100 times one minus the ratio of
mean sums. For the interval we resample the ten adjacent round pairs with
replacement, keeping methods paired and using the same indices across
scenes (seed 236, 10,000 draws, sorted ranks 250 and 9,750). This describes
repeatability on these inputs. Omission tests address scene mix. Neither
accounts for tuning on these same trajectories or transfer to other GPUs.

[scores.csv](scores.csv) comes from separate frozen-oracle runs, retaining
the 52 per-scene quality records and normalizing the width suffix to topk.
The 49 scored steps per K use both current and trailing-three scoring.
Invalid counts cover all 380 frames per K. Both methods have zero invalid
pairs. Spatial reaches 1.0 on all eight recall metrics at both widths.
BVH8 has one exception on 8K Rotated Crossing at K=4, with EE Critical
0.999935 and EE Top-4 0.999970 in both windows. This comparison covers
detector time and recall. It leaves memory, Hash and K=16 open.

## Reproduce on CUDA

From this checkout, set up the pinned detector beside it. The reference
scenes and oracle come from that checkout. The extra source file is the
earlier revision that occupied the third timing position.

```sh
evidence="$PWD/bench/warp_spatial"
work=$(mktemp -d)
git clone https://github.com/hayashikoichi/fast-collision-detection.git "$work/fcd"
cd "$work/fcd"
git checkout --detach 7e39d8ec229d3d4b4cff042e5c8ad9406454ade2
git show bb46453aaf12ccae835f1ef333331e2c1f495065:python/meshlet_knn_warp.py > "$work/full10.py"
for k in 4 8; do
    bash scripts/score_warp.sh --top-k "$k" --backends meshlet-warp --meshlet-spatial --current-frame --json "$work/score$k.json"
done
export PYTHONPATH="$PWD/python:$work"
.venv/bin/python "$evidence/probe.py" "$work/trace.csv"
.venv/bin/python "$evidence/replay.py" "$work/timing.jsonl"
```

Use the same software versions for timing. Replaying needs the scene bridge
built by the first scoring command. No oracle scoring is done by the timer.
