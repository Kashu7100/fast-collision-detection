# Directed VT Multi-Environment Benchmark (`Apple M3`, Metal)

Measured on `Apple M3` (24 GB unified memory, Metal 3.0, `./bench/directed_vt/run_metal.sh`, median of 5 repeats over 24 substeps after 1 warm-up repeat, zero-copy device-only `MTLCommandBuffer` GPU timing via `gpuEndTime - gpuStartTime`).

Scene: deformable target grid (`2,025` vertices, `3,872` faces, `20 cm × 20 cm`) queried by `6,400` external probe points on a curved upper shell (`r = 0.0060 m`, `41.1%` of probes within a `2r` hysteresis-buffered coarse AABB band), swept across `W ∈ {1, 32, 128, 1024}` worlds with heterogeneous per-world phases and origin shifts. Recall is scored **single-step** (not Suite v3's 3-substep window) against the shared exact CPU spatial-hash oracle (`bench/directed_vt/oracle_score.hpp`) using distinct tie-group matching over every Top-4 slot and every Top-4 slot with `d < r/2`, averaged over steps 18–23 (one full `s = 6` cycle) at `W = 1` and `W = 32`.

## Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)

| Backend | Worlds | GPU ms/step | us/world | Detector Mem (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.117 | 116.82 | 4.3 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.054 | 54.02 | 5.1 | — | — | — |
| `directed-bvh8` | 1 | 0.058 | 57.97 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.058 | 57.85 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.030 | 29.72 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.031 | 30.86 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.030 | 29.67 | 0.6 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 7.552 | 235.99 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 19.062 | 595.68 | 144.2 | — | — | — |
| `directed-bvh8` | 32 | 0.618 | 19.30 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.596 | 18.62 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.438 | 13.69 | 10.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 32 | 0.681 | 21.28 | 10.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.487 | 15.22 | 10.2 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 18.063 | 141.11 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 38.167 | 298.18 | 144.2 | — | — | — |
| `directed-bvh8` | 128 | 1.565 | 12.22 | 10.6 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 1.515 | 11.84 | 10.6 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 1.510 | 11.80 | 39.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 2.354 | 18.39 | 39.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 1.351 | 10.55 | 39.8 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 119.500 | 116.70 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 273.156 | 266.75 | 144.2 | — | — | — |
| `directed-bvh8` | 1024 | 14.937 | 14.59 | 84.0 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 12.840 | 12.54 | 84.0 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 13.464 | 13.15 | 316.8 | — | — | — |
| `directed-meshlet` (high) | 1024 | 14.132 | 13.80 | 316.8 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 11.728 | 11.45 | 316.8 | — | — | — |

## Fast lateral shear (~0.18r/step, frequent CFL resets)

| Backend | Worlds | GPU ms/step | us/world | Detector Mem (MiB) | VT Crit | VT Top-4 | Illegal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general-bvh8` (mega-mesh) | 1 | 0.145 | 145.36 | 4.3 | — | — | — |
| `general-meshlet` (mega-mesh) | 1 | 0.080 | 80.44 | 5.1 | — | — | — |
| `directed-bvh8` | 1 | 0.057 | 57.11 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 1 | 0.058 | 57.59 | 0.2 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 1 | 0.032 | 31.88 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (high) | 1 | 0.036 | 36.25 | 0.6 | 100.00% | 100.00% | 0 |
| `directed-meshlet` + AABB mask | 1 | 0.031 | 31.41 | 0.6 | 100.00% | 100.00% | 0 |
| `general-bvh8` (mega-mesh) | 32 | 7.148 | 223.36 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 32 | 15.096 | 471.75 | 144.2 | — | — | — |
| `directed-bvh8` | 32 | 0.450 | 14.06 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-bvh8` + AABB mask | 32 | 0.432 | 13.51 | 2.7 | 100.00% | 100.00% | 0 |
| `directed-meshlet` (s=6) | 32 | 0.468 | 14.62 | 10.2 | 99.96% | 99.95% | 0 |
| `directed-meshlet` (high) | 32 | 0.535 | 16.71 | 10.2 | 99.97% | 99.96% | 0 |
| `directed-meshlet` + AABB mask | 32 | 0.416 | 13.00 | 10.2 | 99.96% | 99.95% | 0 |
| `general-bvh8` (mega-mesh) | 128 | 17.961 | 140.32 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 128 | 39.583 | 309.24 | 144.2 | — | — | — |
| `directed-bvh8` | 128 | 1.563 | 12.21 | 10.6 | — | — | — |
| `directed-bvh8` + AABB mask | 128 | 1.507 | 11.78 | 10.6 | — | — | — |
| `directed-meshlet` (s=6) | 128 | 1.727 | 13.49 | 39.8 | — | — | — |
| `directed-meshlet` (high) | 128 | 1.977 | 15.44 | 39.8 | — | — | — |
| `directed-meshlet` + AABB mask | 128 | 1.483 | 11.58 | 39.8 | — | — | — |
| `general-bvh8` (mega-mesh) | 1024 | 124.435 | 121.52 | 115.8 | — | — | — |
| `general-meshlet` (mega-mesh) | 1024 | 267.573 | 261.30 | 144.2 | — | — | — |
| `directed-bvh8` | 1024 | 12.741 | 12.44 | 84.0 | — | — | — |
| `directed-bvh8` + AABB mask | 1024 | 11.943 | 11.66 | 84.0 | — | — | — |
| `directed-meshlet` (s=6) | 1024 | 13.628 | 13.31 | 316.8 | — | — | — |
| `directed-meshlet` (high) | 1024 | 16.284 | 15.90 | 316.8 | — | — | — |
| `directed-meshlet` + AABB mask | 1024 | 12.214 | 11.93 | 316.8 | — | — | — |
