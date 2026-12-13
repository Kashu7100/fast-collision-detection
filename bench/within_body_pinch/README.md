# Within-body opposing contact patches

**In a single-body three-layer uniform ribbon pinch, nearest-only `K = 4` and `K = 8` cover `0%` of bilateral middle-web supports (`Core Both Sides`) across all four uniform grid resolutions (`n = 10, 12, 14, 16`) and all three critical-band poses.** Nearest `K = 16` recovers `100%` bilateral coverage at `n = 10` and `12` (`pitch = 3.20` and `2.67 mm`), while falling back to `0%` bilateral coverage once uniform pitch drops below the `2.4 mm` 1-ring cutoff (`n = 14` and `16`, `pitch = 2.29` and `2.00 mm`).

This standalone CPU benchmark is a single-body (`compCount == 1`), uniform-resolution counterpart to the three-body guided pinch in [`bench/rigid_deformable/grasp.cpp`](../rigid_deformable/grasp.cpp) and [`BUDGET.md`](../rigid_deformable/BUDGET.md) for [#202](https://github.com/LuckyIYI/fast-collision-detection/issues/202). It keeps the frozen eligibility rule from [`cuda/bench/oracle.hpp`](../../cuda/bench/oracle.hpp) fixed (`d < r = 7.5 mm`, non-incident, 1-ring vertex-adjacent allowed only when `d < 2.4 mm`) and leaves all production backends, default paths, and Suite v3 scoring untouched.

## Geometry and ground-truth solver contacts

A single flat rectangular sheet of width `32 mm` (`n` uniform subdivisions in `z`, `pitch = 32 mm / n`) and uniform longitudinal step `pitch` is folded isometrically through two `C^1` three-arc U-bends (`|y| >= 16 mm + pitch >= 18 mm`, outside `r = 7.5 mm` of the central `20 mm × 20 mm` active footprint) into three parallel `32 mm × 32 mm` layers:

- `Flap-` at `x = -g_-` (approaching `Core` from `-x`),
- `Core` (middle web) at `x = 0`,
- `Flap+` at `x = +g_+` (approaching `Core` from `+x`).

Every rest-pose quad across `Flap-`, both U-bends, `Core`, and `Flap+` has identical side length `pitch`. Startup checks verify `compCount == 1`, uniform rest edge lengths (`pitch` and `sqrt(2) * pitch`), zero U-bend triangles within `r = 7.5 mm` of the active `[-10 mm, +10 mm]^2` pinch zone, and rest-pose separation `> 7.5 mm` (`>= 32 mm`) with graph distance `> 4` (`>= n` hops) for all cross-patch pairs.

| `n` | Pitch (mm) | Vertices | Faces | Edges | Active `Core` vertices (`[-10, +10]^2` mm) |
|---:|---:|---:|---:|---:|---:|
| 10 | 3.20 | 627 | 1,120 | 1,746 | 49 |
| 12 | 2.67 | 871 | 1,584 | 2,454 | 49 |
| 14 | 2.29 | 1,155 | 2,128 | 3,282 | 81 |
| 16 | 2.00 | 1,479 | 2,752 | 4,230 | 121 |

Three poses inside the `< 3.75 mm` (`0.5 r`) critical contact band are evaluated in both normal (`reversed = 0`) and reversed (`reversed = 1`) vertex/face orders:

1. `symmetric` (`g_- = 2.85 mm`, `g_+ = 2.85 mm`, `shear = [0, 0] mm`): matches the `2.85 mm` closed pinch gap in `grasp.cpp`.
2. `offcenter` (`g_- = 2.35 mm`, `g_+ = 2.95 mm`, `shear = [0, 0] mm`): `0.30 mm` transverse deflection of `Core` around a `2.65 mm` mean gap, removing cross-patch distance ties while keeping both sides inside `< 3.75 mm`.
3. `offcenter_sheared` (`g_- = 2.35 mm`, `g_+ = 2.95 mm`, `shear = [+0.37, +0.21] mm` on `Core`): adds a sub-cell tangential load offset (cf. the `0.37 mm` offset in `grasp.cpp`'s `patchTest()`) so every active `Core` vertex projects strictly into the interior of one unique covering triangle on `Flap-` and one unique covering triangle on `Flap+`.

Ground-truth solver-required support uses `grasp.cpp`'s 2D transverse (`yz`) normal-projection test `covers(v, f)`:

- `Core -> Flap-` / `Core -> Flap+`: active `Core` vertices (`|y|, |z| <= 10 mm`) with at least one selected critical VT pair `(v, f)` covering `v`'s normal projection on `Flap-` / `Flap+`.
- `Core Both Sides`: active `Core` vertices simultaneously covered on **both** opposing interfaces (`Core -> Flap-` and `Core -> Flap+`).
- `Flap- -> Core` / `Flap+ -> Core`: active outer-flap vertices with a selected covering critical VT pair on `Core`.

Every exhaustive eligible VT and EE candidate is also labeled into four disjoint roles — `opposing_minus_crit` (`d < 3.75 mm` across `Flap- <-> Core`), `opposing_plus_crit` (`d < 3.75 mm` across `Flap+ <-> Core`), `cross_patch_noncrit` (`3.75 mm <= d < 7.5 mm` across folds), and `same_layer_local` (local same-sheet neighborhood) — so offline ranking comparisons can report both what is recovered and what is displaced.

## Nearest-only baseline (`K = 4 / 8 / 16` vs `All`)

All `K = 4, 8, 16` runs and exhaustive `All` pools are cross-checked at runtime against `fcd_bench::oracle::evaluate(mesh, pos, r, K)`. Under `reversed = 1`, `Core Both Sides` is identical in every configuration; `symmetric` mirrors `Core -> Flap-` and `Core -> Flap+` on exact distance ties, while `offcenter` and `offcenter_sheared` are 100% invariant.

### `offcenter_sheared` (`g_- = 2.35 mm, g_+ = 2.95 mm, shear = [+0.37, +0.21] mm`, either index order)

| `n` | Pitch | Budget | `Core -> Flap-` | `Core -> Flap+` | `Core Both Sides` | `Flap- -> Core` | `Flap+ -> Core` | Active-`Core` VT (`opp- / opp+ / noncrit / local`) | Full-mesh EE (`opp- / opp+ / noncrit / local`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3.20 mm | `K=4` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 98 / 0 / 0 / 98 | 880 / 980 / 72 / 5,017 |
| 10 | 3.20 mm | `K=8` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 294 / 0 / 0 / 98 | 2,487 / 2,702 / 343 / 8,281 |
| 10 | 3.20 mm | `K=16` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 343 / 343 / 0 / 98 | 5,422 / 4,863 / 2,557 / 14,461 |
| 10 | 3.20 mm | `All` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 539 / 343 / 3,710 / 1,764 | 7,598 / 5,223 / 64,243 / 44,131 |
| 12 | 2.67 mm | `K=4` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 98 / 0 / 0 / 98 | 1,196 / 1,315 / 23 / 7,245 |
| 12 | 2.67 mm | `K=8` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 294 / 0 / 0 / 98 | 3,416 / 3,721 / 219 / 12,099 |
| 12 | 2.67 mm | `K=16` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 392 / 294 / 0 / 98 | 7,845 / 8,003 / 1,312 / 21,416 |
| 12 | 2.67 mm | `All` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 833 / 539 / 4,508 / 1,862 | 15,611 / 10,813 / 103,799 / 73,646 |
| 14 | 2.29 mm | `K=4` | 0/81 (0.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 0/81 (0.0%) | 0/81 (0.0%) | 0 / 0 / 0 / 324 | 1 / 0 / 0 / 13,108 |
| 14 | 2.29 mm | `K=8` | 0/81 (0.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 0/81 (0.0%) | 0/81 (0.0%) | 0 / 0 / 0 / 648 | 158 / 167 / 0 / 25,877 |
| 14 | 2.29 mm | `K=16` | 81/81 (100.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 81/81 (100.0%) | 81/81 (100.0%) | 162 / 0 / 0 / 1,134 | 3,589 / 3,766 / 75 / 44,720 |
| 14 | 2.29 mm | `All` | 81/81 (100.0%) | 81/81 (100.0%) | **81/81 (100.0%)** | 81/81 (100.0%) | 81/81 (100.0%) | 1,863 / 1,134 / 10,107 / 7,002 | 27,112 / 17,904 / 201,262 / 198,076 |
| 16 | 2.00 mm | `K=4` | 0/121 (0.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 0/121 (0.0%) | 0/121 (0.0%) | 0 / 0 / 0 / 484 | 1 / 0 / 0 / 16,900 |
| 16 | 2.00 mm | `K=8` | 0/121 (0.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 0/121 (0.0%) | 0/121 (0.0%) | 0 / 0 / 0 / 968 | 176 / 4 / 0 / 33,606 |
| 16 | 2.00 mm | `K=16` | 121/121 (100.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 121/121 (100.0%) | 0/121 (0.0%) | 242 / 0 / 0 / 1,694 | 4,391 / 1,254 / 56 / 61,581 |
| 16 | 2.00 mm | `All` | 121/121 (100.0%) | 121/121 (100.0%) | **121/121 (100.0%)** | 121/121 (100.0%) | 121/121 (100.0%) | 3,025 / 2,057 / 19,734 / 12,584 | 38,808 / 27,662 / 314,361 / 316,580 |

### `symmetric` (`g_- = 2.85 mm, g_+ = 2.85 mm, shear = [0, 0] mm`, `reversed = 0`)

| `n` | Pitch | Budget | `Core -> Flap-` | `Core -> Flap+` | `Core Both Sides` | `Flap- -> Core` | `Flap+ -> Core` | Active-`Core` VT (`opp- / opp+ / noncrit / local`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | 3.20 mm | `K=4` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 98 / 0 / 0 / 98 |
| 10 | 3.20 mm | `K=8` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 294 / 0 / 0 / 98 |
| 10 | 3.20 mm | `K=16` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 354 / 332 / 0 / 98 |
| 12 | 2.67 mm | `K=4` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 98 / 0 / 0 / 98 |
| 12 | 2.67 mm | `K=8` | 49/49 (100.0%) | 0/49 (0.0%) | **0/49 (0.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 294 / 0 / 0 / 98 |
| 12 | 2.67 mm | `K=16` | 49/49 (100.0%) | 49/49 (100.0%) | **49/49 (100.0%)** | 49/49 (100.0%) | 49/49 (100.0%) | 360 / 326 / 0 / 98 |
| 14 | 2.29 mm | `K=4` | 0/81 (0.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 0/81 (0.0%) | 0/81 (0.0%) | 0 / 0 / 0 / 324 |
| 14 | 2.29 mm | `K=8` | 0/81 (0.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 0/81 (0.0%) | 0/81 (0.0%) | 0 / 0 / 0 / 648 |
| 14 | 2.29 mm | `K=16` | 81/81 (100.0%) | 0/81 (0.0%) | **0/81 (0.0%)** | 81/81 (100.0%) | 81/81 (100.0%) | 162 / 0 / 0 / 1,134 |
| 16 | 2.00 mm | `K=4` | 0/121 (0.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 0/121 (0.0%) | 0/121 (0.0%) | 0 / 0 / 0 / 484 |
| 16 | 2.00 mm | `K=8` | 0/121 (0.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 0/121 (0.0%) | 0/121 (0.0%) | 0 / 0 / 0 / 968 |
| 16 | 2.00 mm | `K=16` | 0/121 (0.0%) | 0/121 (0.0%) | **0/121 (0.0%)** | 0/121 (0.0%) | 0/121 (0.0%) | 0 / 0 / 0 / 1,936 |

Two structural effects appear across the uniform resolution sweep under the fixed eligibility rule:

1. **Opposing-patch redundancy (`n = 10, 12`, `pitch > 2.4 mm`).** Only two diagonal 1-ring local triangles (`d = pitch / sqrt(2) < 2.4 mm`) pass the crease exception on `Core`, yet six triangles from the nearer opposing patch (`1` covering face plus `5` adjacent faces on `Flap-`) fill the remaining six slots of `K = 8`, leaving `0` slots for `Flap+` (`Core Both Sides = 0%`). Nearest `K = 16` reaches `Flap+` and recovers `100%`.
2. **Same-layer saturation (`n = 14, 16`, `pitch < 2.4 mm`).** Once axis-aligned 1-ring triangles (`d = pitch`) cross below the fixed `2.4 mm` threshold, `14` same-layer local triangles (`16` at `n = 16` when including two 2-hop triangles at `2.83 mm`) precede `2.85 mm` opposing faces, starving `K = 4` and `K = 8` on both sides and keeping `Core Both Sides` at `0%` even for `K = 16`.

## Reproduce and plug in offline ranking variants

Run from the repository root with any C++17 compiler (no GPU, CUDA, or Metal required):

```bash
bash bench/within_body_pinch/run.sh
bash bench/within_body_pinch/run.sh --csv > .build/within-body-pinch/baseline.csv
```

Candidate ranking is isolated in `selectNearestK(candidates, k)` at the top of [`bench/within_body_pinch/main.cpp`](main.cpp). Each `Candidate` precomputes `d2`, target `id`, flat rest-pose `restD2`, and deformed closest-point vector `delta` (plus `role` for post-selection auditing), so offline `K = 8` ranking alternatives can be evaluated directly against the same fixed candidate pools.
