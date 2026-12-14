# Directed VT Multi-Environment Benchmark (`Apple M3`, Metal)

**Corrected baseline.** These measurements supersede the earlier comparison. With 32, 128
and 1,024 requested worlds the previous general detectors processed 62, 155 and 1,054
worlds per step and shared history across unrelated worlds. We withdraw the speedup and
memory ratios from that run. Both changes affect the comparison.

At 32 worlds the general Meshlet baseline took **2.087 ms/step** for fine substeps and
**3.091 ms/step** for fast shear. Directed Meshlet (`s=6`, no mask) took **0.473** and
**0.489 ms/step**, respectively. The general detector also evaluates target self-contact
and edge pairs. Directed VT only evaluates probe-to-target pairs. In fast shear at 32
worlds, directed Meshlet reached 99.96% critical and 99.95% Top-4 recall. Directed BVH8
reached 100% on both metrics in 0.447 ms/step.

## Measurement conditions

- The scene uses a deformable 20 × 20 cm grid (2,025 vertices, 3,872 faces), 6,400 probes
  on a curved shell and a 6 mm query radius. Worlds have different phases and origins.
  The optional coarse AABB mask keeps 41.1% of probes active.
- Each general detector owns a consecutive group of up to 31 worlds. The last detector
  uses the exact remainder. Each world stays in its own slot for all 24 steps. All
  detectors reset once per trajectory. Detector memory estimates include all resident
  chunks and exclude standalone staging buffers and benchmark inputs and outputs.
- We ran [`./bench/directed_vt/run_metal.sh`](../run_metal.sh) with the SwiftPM
  release build of FastCollisionC and `clang++ -O3` for the C++ harness.
  The benchmark sums Metal
  command buffer GPU durations (`gpuEndTime - gpuStartTime`) across a trajectory,
  divides by 24 steps and reports the median of five trajectories after one warm-up.
- For directed methods at 1 and 32 worlds, the [CPU oracle](../oracle_score.hpp)
  scores each step independently and averages recall over steps 18–23. Critical
  contacts have distance below half the query radius. Illegal counts sum over those
  six steps. Dashes indicate unscored cases.

## Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)

| Backend | Worlds | GPU ms/step | us/world | Detector Mem (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.108 | 107.68 | 4.3 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.054 | 54.40 | 5.1 | — | — | — |
| `directed-bvh8` | 1 | 0.082 | 82.02 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.082 | 82.33 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.042 | 42.50 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.051 | 50.95 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.067 | 66.55 | 0.6 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 3.413 | 106.67 | 120.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 2.087 | 65.23 | 149.3 | — | — | — |
| `directed-bvh8` | 32 | 0.491 | 15.34 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.471 | 14.73 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.473 | 14.77 | 10.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 32 | 0.500 | 15.61 | 10.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.406 | 12.69 | 10.2 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 13.562 | 105.96 | 478.5 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 8.019 | 62.65 | 594.6 | — | — | — |
| `directed-bvh8` | 128 | 1.665 | 13.00 | 10.6 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 1.661 | 12.98 | 10.6 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 1.652 | 12.91 | 39.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 1.821 | 14.23 | 39.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 1.490 | 11.64 | 39.8 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 103.431 | 101.01 | 3827.1 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 61.354 | 59.92 | 4762.1 | — | — | — |
| `directed-bvh8` | 1024 | 12.851 | 12.55 | 84.0 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 12.396 | 12.11 | 84.0 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 12.684 | 12.39 | 316.8 | — | — | — |
| `directed-meshlet` (high) | 1024 | 14.181 | 13.85 | 316.8 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 11.231 | 10.97 | 316.8 | — | — | — |

## Fast lateral shear (~0.18r/step, frequent CFL resets)

| Backend | Worlds | GPU ms/step | us/world | Detector Mem (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.104 | 104.33 | 4.3 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.079 | 78.89 | 5.1 | — | — | — |
| `directed-bvh8` | 1 | 0.057 | 57.28 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.057 | 56.91 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.032 | 32.06 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.036 | 35.70 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.032 | 31.73 | 0.6 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 3.265 | 102.04 | 120.2 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 3.091 | 96.59 | 149.3 | — | — | — |
| `directed-bvh8` | 32 | 0.447 | 13.96 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.433 | 13.53 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.489 | 15.29 | 10.2 | 99.96% | 99.95% | 0 |
| `directed-meshlet` (high) | 32 | 0.580 | 18.13 | 10.2 | 99.97% | 99.96% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.417 | 13.03 | 10.2 | 99.96% | 99.95% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 13.022 | 101.74 | 478.4 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 12.351 | 96.49 | 594.6 | — | — | — |
| `directed-bvh8` | 128 | 1.573 | 12.29 | 10.6 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 1.491 | 11.65 | 10.6 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 1.679 | 13.11 | 39.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 1.982 | 15.48 | 39.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 1.482 | 11.57 | 39.8 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 104.142 | 101.70 | 3826.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 100.022 | 97.68 | 4762.1 | — | — | — |
| `directed-bvh8` | 1024 | 12.551 | 12.26 | 84.0 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 12.143 | 11.86 | 84.0 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 13.876 | 13.55 | 316.8 | — | — | — |
| `directed-meshlet` (high) | 1024 | 16.766 | 16.37 | 316.8 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 12.604 | 12.31 | 316.8 | — | — | — |
