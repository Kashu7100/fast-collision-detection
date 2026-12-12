# Four slots full of the query's own sheet let a falling sheet through

A cloth sheet falls onto a sheet lying on the floor, in Newton VBD. At the last search before they meet, the sheets are 2.43 mm apart, inside the 7.5 mm query radius. With four slots, exact BVH8 lists nothing from the other sheet for any of the 1,401 vertices that then cross, and for only 5 of the 2,145 edges that then cross. During the next substep the upper sheet passes through the lower one. Top-4 and critical recall stay at 100% (VT) and at least 99.99% (EE) at every search, single-step and three-step. The frozen oracle's own Top-4 holds the same pairs.

With eight slots, exact BVH8 lists the other sheet for every one of those vertices and the sheets stay apart. For [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160), this is a contact that never qualified under the four-slot limit, not a missed one. The [returning fold (#170)](../returning_fold/README.md) is the opposite case: its pairs qualified but were not searched in time, and exact BVH8 did not cross.

**What is already known.** [#61](https://github.com/LuckyIYI/fast-collision-detection/issues/61) (item 3, @trbielec) reports the static fact for 2 mm triangles: the own sheet fills Top-4 on every backend, exact included. [#166](https://github.com/LuckyIYI/fast-collision-detection/pull/166) (@keertimanney) showed that exact BVH8 can score 100% critical VT recall while self candidates crowd out cross-body slots, and that a two-pad grasp drops its block at K=4. Its gap stays positive, so it does not test penetration. [#169](https://github.com/LuckyIYI/fast-collision-detection/pull/169) (@keertimanney) measured the other limit on a sleeve: too many external partners per owner held both K=4 detectors to 38% of critical pairs, and no run crossed. The paper's fine-crumple, twist and NeDO rows show that four-slot detectors, exact BVH8 included, penetrate in aggregate. This case adds a cloth-on-cloth crossing traced to self candidates, with 100% Top-4 recall, every backend on the same positions, and a boundary in three parameters. The section [What this does not show](#what-this-does-not-show) explains why it does **not**, by itself, explain the fine-crumple row.

![Mean height of sheet B above sheet A per search, and the outcome at fourteen starting heights](crowded_slots.png)

## Reproduce

Run from the repository root on an Apple GPU. The recorded runs used [3354b1c](https://github.com/LuckyIYI/fast-collision-detection/commit/3354b1c), an Apple M5, macOS 26.5.1, Swift 6.3.3, Python 3.12.13, Newton 1.8.0 and Warp 1.20.0 (CPU), and NumPy 2.5.5. The full run takes about 15 minutes.

```sh
pip install newton==1.8.0 warp-lang==1.20.0 numpy matplotlib
bash bench/failure_modes/crowded_slots/run.sh            # all tables below, and crowded_slots.png
```

Recordings and results go to `.build/crowded-slots-out` (set `OUT` to change it). The script also rewrites the figure, [`trace.csv`](trace.csv) (every scored column for searches 3 to 8 of each recorded detector) and [`trace_split.txt`](trace_split.txt) (the split at search 6). STNC-Hash numbers vary from run to run; the exact detectors repeat identically.

[`build_k.sh`](build_k.sh) builds a copy of the Metal C library under `.build/crowded-slots`. Its `fcd_create` also reads `FCDK_ST_TOPK` (Swift `CollisionConfig.stTopK`, 4 or 8, which Hash and Meshlet both use) and `FCDK_BVH_TOPK` (`bvhTopK`, 4 to 16). The public C header does not expose K. The library copy changes three lines of `FastCollisionC.swift` and leaves kernels, scenes, oracle and the public header unchanged. The solver, materials, detector swap and penetration counter come unchanged from [`bench/closed_loop/closed_loop.py`](../../closed_loop/closed_loop.py). Only the scene is new.

| File | Purpose |
|---|---|
| `crowded_slots.py` | The scene, and a closed-loop run per `detector:K`. Records each search with `--record`. |
| `score.cpp`, `score.py` | Score each recorded search with the frozen `cuda/bench/oracle.hpp`. Top-4 and critical recall use the scoreboard's tie groups and three-step window (`windowRecall` from `cuda/bench/main.cpp`). The exhaustive columns call the same oracle with unlimited K. |
| `trace.py` | At the last search before the crossing, separates "never qualified" from "missed" for every query that crosses. |
| `verify.py` | Recomputes crossings in float64 from stored coordinates. It uses no Warp or detector code. |
| `plot.py`, `summarize.py` | Produce the figure, the tables and the small trace files. |
| `trace.csv`, `trace_split.txt` | Searches 3 to 8 of every recorded detector, as `score.cpp` prints them. `top4_slots` counts the oracle's Top-4 slots and `top4_cross` those holding the other sheet. `_1` and `_3` are one-step and three-step recall. `cross_r` and `cross_margin` count pairs between the sheets within r and within 2 mm, and `_emitted` how many of them the detector listed. `emitted_beyond_r` counts listed pairs outside r or the filter (0 everywhere). |
| `build_k.sh`, `kdet.py` | Build the library copy that accepts K, and open a detector at a given K from Python. |

## The case

| | |
|---|---|
| Sheets | Two equilateral sheets of 28 × 32 vertices (`closed_loop.sheet("equilateral")`), h = 2.6 mm, about 7 cm across. `--n 10` (99 vertices each) is the smallest size at which K=4 still crosses and K=8 does not. |
| Motion | Sheet A lies on the floor. Sheet B starts 12.0 mm above it, turned 7° and shifted by (0.37 h, 0.21 h), moving down at 3 m/s with gravity on. |
| Solver | Newton VBD as in `closed_loop.py`: 60 fps, 10 substeps, 4 iterations, two searches per substep, 2 mm contact distance, 5.5 mm extra detection distance. Self-contact is on for both sheets. |
| Query radius | r = 7.5 mm. Critical distance r/2 = 3.75 mm. r/h = 2.88. Every rest edge is h, so the mean edge is h. |
| Filter | Unchanged: skip incident primitives, and skip one-ring-adjacent targets beyond 2.4 mm. |
| Detectors | Exact BVH8 (refit and query at every search) with K = 4, 8, 16. Exact grid hash (Metal keeps an exact Top-4). STNC-Hash stride 1 and 2, and STNC-Meshlet default and high recall, each with K = 4 and 8. Newton's own detector returns every pair in range with its one-ring filter off, using 512 rows so that none overflow. |
| Motion per search | VBD caps displacement between searches at 0.5 × 0.85 × r = 3.19 mm = **0.425 r**. Sheet B moves exactly this far in each substep, a realized 1.91 m/s. The two searches inside a substep see the same positions for B, and A moves by at most 0.03 mm. The 3 m/s start only ensures that the cap is reached. |
| Overflow | No detector reported more pairs than its output capacity, and no solver row dropped a contact after any search, in any run. Newton's own detector, with its default of 128 rows, dropped 1,577,860 entries over the 60 searches of three frames (and still did not cross); the reference runs use 512 rows and drop none. |

## First divergence

Positions are bit-identical in every arm through search 6. That is the second search of substep 2. The first difference is at search 7. "Within r" counts every pair between the sheets that the frozen filter keeps. Nothing lies within the 2 mm contact distance before search 7.

| Search | Mean height of B above A (mm) | Closest pair between the sheets (mm) | Pairs between the sheets within r, VT / EE | Emitted by exact BVH8 K=4, VT / EE | Emitted by exact BVH8 K=8, VT / EE | BVH8 K=4 Top-4 recall, VT / EE, one step and three steps |
|---:|---:|---:|---:|---:|---:|---|
| 3 | 5.65 | 5.649 | 63,299 / 157,379 | 0 / 24 | 0 / 334 | 100% / 99.990%, 100% / 99.995% |
| 4 | 5.62 | 5.621 | 63,894 / 158,791 | 0 / 24 | 0 / 334 | 100% / 100%, 100% / 100% |
| 5 | 2.46 | 2.459 | 113,534 / 274,815 | 231 / 343 | 4,374 / 5,979 | 100% / 100%, 100% / 100% |
| 6 | 2.44 | 2.432 | 113,769 / 275,361 | 231 / 343 | 4,374 / 5,980 | 100% / 100%, 100% / 100% |
| 7 | K=4: −0.48; K=8: +0.48 | | | | | |

Critical recall is also 100% (VT) and at least 99.99% (EE) at every search, in both windows. The 231 VT pairs at search 5 belong to vertices on the sheet borders, which have fewer in-plane neighbours. The rest of sheet B passes through the interior of A.

**Never qualified, not missed.** [`trace.py`](trace.py) collects every pair whose coplanarity volume changes sign between searches 6 and 7 in the K=4 run: 1,401 vertex–triangle and 4,473 edge–edge pairs. That gives 1,401 query vertices and 2,145 owner edges, the lower edge ID owning an EE pair. At search 6 it asks which lists hold an entry from the other sheet.

| At search 6 | VT queries with an entry from the other sheet | EE owners |
|---|---:|---:|
| Frozen oracle Top-4 | **0 / 1,401** (all 5,604 slots on the query's own sheet) | **5 / 2,145** (8,575 of 8,580 slots) |
| Frozen oracle Top-8 | 1,401 | 2,134 |
| Every filtered pair within r | 1,401 | 2,145 |
| Exact BVH8, K=4 / 8 / 16 | 0 / 1,401 / 1,401 | 5 / 2,134 / 2,145 |
| Exact grid hash (Top-4) | 0 | 5 |
| STNC-Hash stride 1, K=4 / 8 | 0–9 / 1,401 | 5–6 / 2,134–2,136 |
| STNC-Hash stride 2, K=4 / 8 | 25–55 / 1,369–1,393 | 6–9 / 2,107–2,134 |
| STNC-Meshlet, K=4 / 8 | 0 / **0** | 0 / **0** |

Exact BVH8 at K=4 matches the oracle's Top-4 exactly: the pair was never in the target. At K=8, BVH8 and both Hash strides list the other sheet almost everywhere the oracle's Top-8 does. Meshlet lists it nowhere, even at K=8, so its failure here is a **miss**. A suspected cause, not isolated, is the reuse of lists between discovery steps at 0.425 r per substep. Ranges are over four recordings, three at fff2efb and one at 3354b1c; Meshlet's columns did not change between the two revisions.

The first crossing found by `verify.py` is edge 7 of A (vertices 2–30), which crosses triangle 1782 of B by search 7. The pair was 2.436 mm apart at search 6. All 414 edge–triangle crossings at the end of the frame are between the two sheets.

## Closed loop

Three frames, three repeats per detector at 3354b1c. STNC-Hash varies from run to run, so its rows pool nine runs: these three, one earlier set with `run.sh`'s settings at fff2efb, and one before that (the Hash kernels are the same at both revisions). A run counts as crossing if any edge passes through a triangle at the end of a frame (the `closed_loop.py` count), **or** if a vertex sweeps through a triangle of the other sheet between two searches. The sign of its coplanarity volume must change and the contact must fall strictly inside the triangle at the bisected root. The second test is needed because a flat sheet can pass completely through the other within one substep. It then leaves no edge crossing at the end of the frame. Meshlet K=4 did this in a one-frame run: 0 crossings at the frame end, 1,632 swept.

| Detector | Runs crossing | Vertices swept through the other sheet | Frame-end crossings | First swept search |
|---|---:|---:|---:|---:|
| Exact BVH8, K=4 | 3/3 | 1,401 | 414 | 7 |
| Exact grid hash (Top-4) | 3/3 | 1,400 | 412 | 7 |
| Exact BVH8, K=8 | **0/3** | 0 | 0 | – |
| Exact BVH8, K=16 | 0/3 | 0 | 0 | – |
| Newton, every pair, no 1-ring filter | 0/3 | 0 | 0 | – |
| STNC-Hash stride 1, K=4 | 9/9 | 1,373–1,397 | 416–532 | 7 |
| STNC-Hash stride 1, K=8 | 3/9 | 0–2 | 0–12 | 7 |
| STNC-Hash stride 2, K=4 | 9/9 | 1,290–1,346 | 827–1,045 | 7 |
| STNC-Hash stride 2, K=8 | 9/9 | 31–68 | 196–388 | 7 |
| STNC-Meshlet, K=4 | 3/3 | 2,941 | 291 | 7 |
| STNC-Meshlet, K=8 | 3/3 | 2,848 | 305 | 7 |
| STNC-Meshlet high recall, K=4 | 3/3 | 2,941–2,943 | 294–296 | 7 |
| STNC-Meshlet high recall, K=8 | 3/3 | 2,849–2,851 | 317–318 | 7 |
| No self-contact | 3/3 | – | 48 | – |

All detectors cross at K=4 on the same positions. At K=8 exact BVH8 stays clean, and Hash cuts the swept count to at most 2 (stride 1, 3 of 9 runs) or 31–68 (stride 2), against about 1,300 at K=4. Hash's residual crossings at K=8 are not isolated. Meshlet does not improve, consistent with the miss above.

## Why: in-plane ties at 0.866 h

Take a vertex of an equilateral sheet. The six triangles just beyond its one-ring touch a one-ring neighbour, so the filter drops them unless they are within 2.4 mm. They are 0.866 h away. At h = 2.6 mm that is 2.252 mm, so all six are kept as exact ties. They are also critical, being closer than 3.75 mm. Four of the six fill every Top-4, so every other surface farther than 2.252 mm ranks seventh or later. Edge owners are crowded the same way: 8,575 of the 8,580 oracle Top-4 slots in the table above are on the query's own sheet. The next same-sheet triangles are 4.50 mm away, so Top-8 can hold the other sheet up to that distance.

Newton's VBD stops two primitives from crossing between searches only if the search listed them. For each listed pair, `_penetration_free_truncation` keeps both sides behind a plane between them. An unlisted pair is limited only by the isotropic 3.19 mm bound. So the four-slot list loses the sheet B pairs that bound motion, not a contact force: at search 6 no pair is within 2 mm.

That gives a prediction with no free parameter. **Exact K=4 crosses if and only if, at the last search before the sheets meet, they are between 0.866 h and the distance closed in one substep.** Here that window is 2.25 mm to 3.19 mm. Each check below changes one parameter.

**Starting height**, 0.1 mm steps. All fourteen outcomes fall where predicted: crossing for 2.34 to 3.14 mm, none at 2.24 mm or below, and none at 3.24 mm or above. The 2.24 mm case is only 0.01 mm under the lower bound, and 3.14 mm only 0.05 mm under the upper one. K=8 is clean at all fourteen, because the next same-sheet candidates are at 4.50 mm, beyond the 3.19 mm a substep can close.

| Start (mm) | 11.6 | 11.7 | 11.8 | 11.9 | 12.0 | 12.1 | 12.2 | 12.3 | 12.4 | 12.5 | 12.6 | 12.7 | 12.8 | 12.9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Height at the last search before meeting (mm) | 2.04 | 2.14 | 2.24 | 2.34 | 2.44 | 2.54 | 2.64 | 2.74 | 2.84 | 2.94 | 3.04 | 3.14 | 3.24 | 3.34 |
| Exact BVH8, K=4 | – | – | – | crossed | crossed | crossed | crossed | crossed | crossed | crossed | crossed | crossed | – | – |
| Exact BVH8, K=8 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

**Edge length.** The crease exception admits the six ties only while 0.866 h < 2.4 mm, that is h < 2.771 mm. At six starting heights from 10.0 to 12.8 mm, exact K=4 crossed at 2 of 6 for h = 2.6 and 2.7 mm. It crossed at **0 of 6 for h = 2.8 and 2.9 mm**, with r and the motion unchanged. There, the nearest same-sheet candidates are 4.85 mm away.

**Speed.** Below the cap, a substep closes v0 × 1/600 s plus a little gravity. With v0 ≤ 1.2 m/s, closure stays below 2.25 mm and exact K=4 never crossed, 0 of 12 starting heights. With 1.4 and 1.6 m/s, it crossed at one starting height each, the one landing in the window. Ignoring air drag, a 1.4 m/s fall corresponds to dropping the sheet from about 10 cm.

## What this does not show

- **It does not explain the fine crumple by itself.** The fine crumple's right-triangle mesh (n = 180, size 0.6 m, h = 3.352 mm; r/h = 2.24 on the axis edge, 1.97 on the mean edge) crowds only half its vertices. Each valence-4 vertex there has four ties at h/√2 = 2.370 mm, just under 2.4 mm. At valence-8 vertices the fourth same-sheet candidate is 6.70 mm away, so the other sheet stays listed at half the vertices. The same flat drop at that spacing, exact BVH8 K=4, crossed at **0 of 9** starting heights from 10.0 to 13.2 mm. Folds in a crumple may crowd more queries. That was not tested here.
- STNC-Hash's VT Top-4 recall is below 100% on this mesh even before contact: 85–97% at stride 1 and 78–90% at stride 2, searches 2–6, because it does not always find all six ties. The 100% score therefore applies to exact BVH8 and, at 97–100%, to Meshlet, not to Hash. At the 1,401 vertices that cross, Hash's lists at search 6 are nearly as blind as the oracle's: only 0–9 (stride 1) and 25–55 (stride 2) hold an entry from the other sheet.
- **The self/external split was not tested.** Sheets A and B are separate cloth bodies, so the opt-in independent self and external searches ([#173](https://github.com/LuckyIYI/fast-collision-detection/pull/173)–[#176](https://github.com/LuckyIYI/fast-collision-detection/pull/176), [#180](https://github.com/LuckyIYI/fast-collision-detection/pull/180)) should give sheet B its own slots here. A single sheet folding onto itself would not benefit, because both layers are the same body and the same 0.866 h ties fill the self list.
- At this speed, Meshlet misses the arriving sheet at K=8 too. The K=4 versus K=8 comparison applies only to exact BVH8 and, approximately, Hash.
- The scene is flat on flat with prescribed starting motion. Air drag is absent, and B reaches VBD's displacement cap. It shows that the event can occur at a plausible speed, not how often it occurs in practice. All runs used one machine. Exact detectors gave the same crossing counts in every repeat, and their recorded positions agree exactly between runs through search 7. After the crossing, positions drift by small amounts between runs. A likely cause, not isolated, is a different pair order changing the solver's floating-point sums. Repeat ranges are given for the other detectors.
