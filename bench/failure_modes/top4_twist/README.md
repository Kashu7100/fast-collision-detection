# Perfect Top-4 recall with three edge–face piercings in a closing fold

In this [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160) probe, three neighbours of
edge 424 give the solver the same closest points. Two other edges cross it on the straight
path between CPU endpoints. Both start inside the radius, beyond the four scored slots.

## Reproduce

From the repository root with this directory present, run

```sh
bash bench/failure_modes/top4_twist/run.sh
```

The probe uses the public C API on Linux with CUDA or on Apple silicon with Metal.
Append `--cpu` for the CPU reference and interventions alone (C++17).
The tested upstream base is `f13e53c7e3eabefe755c528dc849868f27248eda`.
To retest that base, copy just this directory onto that revision. No downloads, saved states
or changes to Suite v3 are needed.

## What runs

A 20 × 21 grid curls back on itself with a slight twist. The wings move together under an
initial velocity field and gravity. Mean edge length is 9.319 mm, radius **7.5 mm** and
contact gap 1.5 mm. Each 1/480 s step uses five serial position projection passes, equal
masses, stretch, shear and two-hop links, and frictionless contact planes fixed at step start.
Peak vertex displacement is **0.70235 radii per step**. This is a fast closing fold.

Only the CPU K=4 trajectory advances. All queries see the same float positions at the
start of each step. STNC-Hash (ST-kNN Fast, hash stride 6, `fcd_set_fast_budget(h, 1)`)
and exact BVH8 (stride 1) keep their own search histories. Each list drives a separate one-step solve from the same double positions
and velocities. GPU endpoints never feed the next query.

The [CPU oracle](../../../cuda/bench/oracle.hpp) supplies the current tie groups. We count
covered slots from the current list and from the union of the last three lists, separately
for vertex–triangle (VT) and edge–edge (EE). The oracle excludes incident primitives and
applies its one-ring crease filter (2.4 mm). EE belongs to the lower edge ID. After scoring,
the solver skips pairs with any cross-side vertices within one grid cell in both coordinates.
It processes the remaining IDs in sorted order, VT then EE. On each call the probe compares
[`fcd_get_found_counts`](../../../include/fast_collision.h) before output clamping with
the returned lengths and capacities.

## Trace

The initial mesh and the first four endpoints have zero nonlocal edge–face piercings.
At step 5 all three lists give the same three piercings, **e424/f759, e1176/f265 and
e1177/f265**. Each counts an edge with endpoints strictly on opposite sides of a face
and an intersection inside or on the triangle. IDs start at zero. This counts geometric
incidences at an endpoint, so three incidences need not mean three collision events.

Step 5 Top-4 coverage over five runs per device. Here the single-step and trailing-three
counts coincide for each run. The range reflects variation between ST-kNN runs.

| Method | VT slots | EE slots | Endpoint piercings |
|---|---:|---:|---:|
| ST-kNN Fast, RTX 5090 | 1,200–1,202 / 1,203 | 1,842–1,843 / 1,854 | 3 |
| ST-kNN Fast, H20 | 1,202 / 1,203 | 1,843 / 1,854 | 3 |
| ST-kNN Fast, M5 Pro | 1,202 / 1,203 | 1,842–1,843 / 1,854 | 3 |
| Exact BVH8, all three devices | 1,203 / 1,203 | 1,854 / 1,854 | 3 |
| CPU K=4 reference | 1,203 / 1,203 | 1,854 / 1,854 | 3 |

No output was truncated. The first coverage difference is earlier, at step 1 in the EE
tie group for edge 256 containing 310. Across the entire first step ST-kNN covers 87/97 EE
slots and BVH8 covers 97/97. That difference cannot propagate through the common CPU trajectory.

For e424 the three methods agree. Its row is empty at steps 1–3. At steps 4 and 5 it
holds 1118, 1119, 1120 and 1178. Here are the eligible targets at the start of step 5.

| Distance order | Target edges | mm | In K=4 | CPU straight-line crossing time |
|---|---|---:|---|---|
| 1 | 1178 | 1.50974 | yes | |
| 2–4, tied | 1118, 1119, 1120 | 1.84154 | yes | |
| 5 | 1177 | 1.96269 | no | 0.75924 of step 5 |
| 6 | 1176 | 2.25153 | no | 0.87597 of step 5 |
| 7–9, tied | 1173, 1174, 1175 | 4.70090 | no | |

The three tied edges at 2–4 share vertex 399. All three project onto vertex 159 of e424
and vertex 399 of the target. There is no tie across the cutoff. For ranks 5 and 6 the
probe bisects a signed-volume sign change and checks an interior meeting of the finite
segments. These two local checks interpolate linearly between CPU endpoints. They do
not reconstruct the continuous motion of the solver.

## Change only the contact list

Replay step 5 from the same CPU state, rebuilding contact planes for every row.
The history union has no second K limit. Its size differs between our macOS (4,032) and
Linux (4,052) runs. Both give the same endpoint count. Each swap changes just one pair.

| CPU list | Pairs after solver filter | Endpoint piercings |
|---|---:|---:|
| Current K=4 | 3,039 | 3 |
| Union of K=4 from steps 3–5 | 4,032 or 4,052 | 3 |
| Drop any one of 1118, 1119, 1120 from e424 | 3,038 | 3 |
| Replace that pair with e424/1173 | 3,039 | 3 |
| Replace it with e424/1177 or e424/1176 | 3,039 | 0 for each of six swaps |
| K=5 across the mesh | 3,748 | 0 |
| All eligible pairs inside the radius | 10,396 | 0 |

Even perfect coverage of the four nearest slots can leave this solver without a useful
constraint. The swaps are retrospective controls. They establish sensitivity at one state
and give no online selection rule or general guarantee for K=5.
