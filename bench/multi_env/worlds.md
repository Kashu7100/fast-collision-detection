# Lockstep ST-kNN worlds on CUDA

This benchmark for [#151](https://github.com/LuckyIYI/fast-collision-detection/issues/151)
measures vertex–triangle and edge–edge self-collision on the same moving inputs as
[dispatch scaling](scale.md). All worlds share one topology. Each world has its own
positions, previous positions, hash tables, motion flag, geometry, queues, candidate
buffers and outputs. All worlds advance and reset together.

## Run

Use a Linux machine with one visible GPU, a CUDA toolkit that supports the target
architecture and Python 3.9+. Run from the repository root with a new output directory.

```sh
python3 -B -m unittest discover -s bench/multi_env -p 'test_*.py'
bash bench/multi_env/worlds.sh results-small --smoke
bash bench/multi_env/worlds.sh results-full
python3 -B bench/multi_env/analyze_worlds.py results-full
```

The script builds a standalone executable under the output directory. Set
`FCD_CUDA_ARCH=sm_90` or another architecture when compiling without a visible
GPU. Default builds use `-arch=native`. The smoke test runs the smallest audit
and two measured repeats of the 64-world, 2,048-vertex case.

## How the comparison works

The benchmark compiles the engine into its own translation unit to access the
detector layout directly. It links the regular ST-kNN kernels and instantiates
the same kernel bodies as device functions in a separate namespace for the 2D
launches. Only the benchmark uses `FCD_ST_WORLD_BENCH`. No new C API is required.

The six modes use the same allocations, two-layer shear trajectory, K=4, hash
stride 2, 7.5 mm query radius and disabled fast budget. The first four use
`dispatch.hpp` with eight streams.

| Mode | Work submitted per step |
| --- | --- |
| direct | Encode each detector and join all streams |
| graph | Replay the graph for this step in an ordered window of 24 distinct graphs |
| record | Direct with group markers on scheduled hash steps |
| bounded | Same markers with at most two groups of 16 worlds in flight on those steps |
| native | One grid row per world, up to 256 blocks per world for the long-edge queue |
| tail | Same grid with up to 8 blocks per world draining the same queue |

A shared host counter selects the ping-pong buffers and scheduled hash steps.
The motion-triggered rebuild decision remains local to each world. Graph replay
requires the same starting phase and fixed addresses. Each rollout starts with a
full reset and six direct warmup steps. Never resume direct encoding after
native launches without a reset. The benchmark does not support independent
resets, replaying a single captured step indefinitely, Morton remapping or
expanded adjacency rings.

## Reading the results

The full sweep uses 64 and 1,024 worlds and 2,048 and 8,192 vertices per world.
Discard the first rollout for each mode. Shuffle the six modes with a fixed seed
for odd repeats and reverse the order for even repeats. The analyzer takes the
median across four repeats. The range of the four per-rollout means is included.

- `wall_us` is elapsed host time per world per measured step from the first timing
  event through the final wait, excluding input upload. `event_us` is measured on
  the joined stream and can include idle time.
- `cycle_ms` includes reset, warmup, input transfers and all 24 steps for the
  whole batch. It excludes initial binding, graph construction, CPU scoring and
  any physics solver. Negative `*_vs_graph_pct` means less time than ordered replay.
- Raw `run-*.csv` records memory snapshots in bytes, bind and graph setup times
  in microseconds, compact adjacency flag and state table bytes (`M`). The
  snapshots are cumulative and all modes share the allocations. Timing records
  (`T`) hold mode, repeat, step, then upload, submission, event, wall, warmup,
  cycle and final wait in microseconds. Warmup and cycle are rollout totals repeated
  across steps.
- In a separate untimed rollout, `Q` records world and step after mode, VT/EE
  output counts and four (hits, slots) pairs for VT, EE, critical VT and critical
  EE. The three sampled worlds are 0, N/2 + 1 and N − 1 at steps 6, 17, 24 and 29.
  The input phase offset is 3. Each point has 12 samples per mode.

## Isolation and recall

The cold audit runs 11 distinct trajectories, including a separated world,
stretched meshes and abrupt motion. It repeats after a full reset with a cyclic
shift by three. The first pass runs a full grid with the 256-block limit.
The second uses tiles of 8 and 3 worlds with the 8-block limit. These two
changes are coupled in this stress test. Timing uses the full grid for both.
The program verifies distinct mutable pointers, checks the hash flags on every
step, and checks pair indices, shared vertices, duplicate
outputs, buffer capacity and CPU reference emptiness on sampled steps.

The 512- and 2,048-vertex audits run 130 steps and the 8,192-vertex audit runs 24.
The CPU oracle scores every world for the first 24 steps and then every 17th step
and the last step. The ordered graph path only covers the initial 24 steps.
Compare each mode against direct on **its own matched samples**.

`audit.csv` and `summary.csv` report tie-aware top-K misses and the critical subset
(distance below half the query radius). A lost slot is an excess miss relative to
direct for a given sample and primitive type. Gains are counted separately.
The analyzer writes the summaries, then fails if any critical slots were lost. Equal counts
cannot establish identical pair IDs or guarantee zero penetration.
