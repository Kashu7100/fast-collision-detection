# Four slots full of the query's own sheet let a falling sheet through

A cloth sheet falls onto a sheet lying on the floor, in Newton VBD. At the last search before they meet, the sheets are 2.43 mm apart, inside the 7.5 mm query radius. With four slots, exact BVH8 lists nothing from the other sheet for any of the 1,401 vertices that then cross, and for only 5 of the 2,145 edges that then cross. During the next substep the upper sheet passes through the lower one. Top-4 and critical recall stay at 100% for VT and EE at every search, single-step and three-step. The frozen oracle's own Top-4 holds the same pairs.

With eight slots, exact BVH8 lists the other sheet for every one of those vertices and the sheets stay apart. For [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160), this is a contact that never qualified under the four-slot limit, not a missed one.

**What is already known.** The paper's limitations say that the search can miss a newly arriving sheet when the endpoint lists are full, and that same-body candidates can take all K slots even with exact search. The static form has been measured several times: the query's own sheet fills Top-4 on 2 mm triangles ([#61](https://github.com/LuckyIYI/fast-collision-detection/issues/61), item 3); four same-sheet faces push an opposing face to fifth place in the capacity control of the [Meshlet closing fold](../meshlet_closing_fold/README.md) ([#205](https://github.com/LuckyIYI/fast-collision-detection/pull/205)); and nearest-only K=4 and K=8 never cover both sides of the middle layer of a [three-layer ribbon](../../within_body_pinch/README.md) ([#222](https://github.com/LuckyIYI/fast-collision-detection/pull/222)). None of these runs a solver. With one, [#166](https://github.com/LuckyIYI/fast-collision-detection/pull/166) showed exact BVH8 at 100% critical VT recall while same-body candidates crowd out cross-body slots, and a two-pad grasp that drops its block at K=4 but holds it at K=8. Its gap stays positive, so it does not test penetration. [#169](https://github.com/LuckyIYI/fast-collision-detection/pull/169) measured the other limit on a sleeve: too many external partners per owner held both K=4 detectors to 38% of critical pairs, and no run crossed. Every four-slot detector penetrates in nearly every run of the paper's fine crumple and twist, exact BVH8 included. On a self-folding PBD sleeve in [#202](https://github.com/LuckyIYI/fast-collision-detection/issues/202), exact BVH8 crossed in 4 of 13 runs at K=4 and none at K=8. [#168](https://github.com/LuckyIYI/fast-collision-detection/pull/168) and #202 test other selections on the fine crumple. These count runs over whole scenes rather than tracing one crossing to its cause. The [top-4 twist](../top4_twist/README.md) ([#243](https://github.com/LuckyIYI/fast-collision-detection/pull/243)) is a minimal crossing shared by exact BVH8 at K=4. There, three of edge 424's four slots hold the other wing but resolve to the same closest vertex pair, and the two crossing edges rank fifth and sixth. The [returning fold](../returning_fold/README.md) ([#170](https://github.com/LuckyIYI/fast-collision-detection/pull/170)) is the opposite case to this one: its pairs qualified but were not searched in time, and exact BVH8 did not cross.

**What this case adds.**
- A full-cloth Newton VBD crossing where exact BVH8's four slots hold **nothing** from the arriving sheet for any vertex that crosses. Every slot holds a same-sheet triangle, at 100% Top-4 and critical recall.
- A cause fixed by the mesh: six exact ties at 0.866 h, admitted by the 2.4 mm crease exception. VBD limits motion only for listed pairs, which is why the unlisted sheet passes.
- A boundary with no free parameter, checked against starting height, edge length and speed.
- On the current revision, the effect of two opt-ins, measured instead of predicted. Separate same-sheet and other-sheet searches (4 + 4 slots, [#180](https://github.com/LuckyIYI/fast-collision-detection/pull/180)) keep the sheets apart for Hash and Meshlet. Meshlet's direct spatial discovery ([#233](https://github.com/LuckyIYI/fast-collision-detection/pull/233), [#241](https://github.com/LuckyIYI/fast-collision-detection/pull/241)) fixes Meshlet's K=8 miss but not K=4. A replay traces that miss to the reuse window measured in #205.

The section [What this does not show](#what-this-does-not-show) explains why it does **not**, by itself, explain the fine-crumple row.

![Mean height of sheet B above sheet A per search, and the outcome at fourteen starting heights](crowded_slots.png)

## Reproduce

Run from the repository root on an Apple GPU. The recorded runs used [349383f](https://github.com/LuckyIYI/fast-collision-detection/commit/349383f42e7a21296629b97842ab4bc02ef21e58), an Apple M5, macOS 26.5.1, Swift 6.3.3, Python 3.12.13, Newton 1.8.0 and Warp 1.20.0 (CPU), and NumPy 2.5.5. The full run takes about 30 minutes.

```sh
pip install newton==1.8.0 warp-lang==1.20.0 numpy matplotlib
bash bench/failure_modes/crowded_slots/run.sh            # all tables below, and crowded_slots.png
```

Recordings and results go to `.build/crowded-slots-out` (set `OUT` to change it). The script also rewrites the figure, [`trace.csv`](trace.csv) (every scored column for searches 3 to 8 of each recorded detector) and [`trace_split.txt`](trace_split.txt) (the split at search 6). Exact BVH8 repeats identically. The exact grid hash varied by one swept vertex, and STNC-Hash and STNC-Meshlet vary from run to run.

[`build_k.sh`](build_k.sh) builds a copy of the Metal C library under `.build/crowded-slots`. Its `fcd_create` also reads settings that the public C header does not expose on Metal:

- `FCDK_ST_TOPK` sets Swift `CollisionConfig.stTopK` (4 or 8), used by both Hash and Meshlet.
- `FCDK_BVH_TOPK` sets `bvhTopK` (4 to 16).
- `FCDK_MESHLET_SPATIAL` sets `meshletSpatialDiscovery`.
- `FCDK_BODY_FILTER` and `FCDK_BODY_SPLIT` set `bodyFilter` and pass two body labels split at a vertex index.

The copy changes only `fcd_create` in `FastCollisionC.swift`. Kernels, scenes, the oracle and the public header are unchanged. The solver, materials, detector swap and penetration counter come unchanged from [`bench/closed_loop/closed_loop.py`](../../closed_loop/closed_loop.py). Only the scene is new.

| File | Purpose |
|---|---|
| `crowded_slots.py` | The scene, and a closed-loop run per `detector:K`. `split-<detector>:K` runs two searches with K slots each, one for same-sheet and one for other-sheet pairs, as Swift's `SplitCollisionEngine` does. Records each search with `--record`. |
| `score.cpp`, `score.py` | Score each recorded search with the frozen `cuda/bench/oracle.hpp`. Top-4 and critical recall use the scoreboard's tie groups and three-step window (`windowRecall` from `cuda/bench/main.cpp`). The exhaustive columns call the same oracle with unlimited K. |
| `trace.py` | At the last search before the crossing, separates "never qualified" from "missed" for every query that crosses. |
| `reuse.py` | Replays the recorded positions through fresh detectors, cold or with `fcd_reset` before a chosen search, to locate the Meshlet K=8 miss. |
| `verify.py` | Recomputes crossings in float64 from stored coordinates. It uses no Warp or detector code. |
| `plot.py`, `summarize.py` | Produce the figure, the tables and the small trace files. |
| `trace.csv`, `trace_split.txt` | Searches 3 to 8 of every recorded detector, as `score.cpp` prints them. `top4_slots` counts the oracle's Top-4 slots and `top4_cross` those holding the other sheet. `_1` and `_3` are one-step and three-step recall. `cross_r` and `cross_margin` count pairs between the sheets within r and within 2 mm, and `_emitted` how many of them the detector listed. `emitted_beyond_r` counts listed pairs outside r or the filter (0 everywhere). |
| `build_k.sh`, `kdet.py` | Build the library copy that accepts these settings, and open a detector with them from Python. |

## The case

| | |
|---|---|
| Sheets | Two equilateral sheets of 28 × 32 vertices (`closed_loop.sheet("equilateral")`), h = 2.6 mm, about 7 cm across. `--n 9` (80 vertices each) is the smallest size at which exact K=4 still crosses and K=8 does not; at `--n 8` both cross. |
| Motion | Sheet A lies on the floor. Sheet B starts 12.0 mm above it, turned 7° and shifted by (0.37 h, 0.21 h), moving down at 3 m/s with gravity on. |
| Solver | Newton VBD as in `closed_loop.py`: 60 fps, 10 substeps, 4 iterations, two searches per substep, 2 mm contact distance, 5.5 mm extra detection distance. Self-contact is on for both sheets. |
| Query radius | r = 7.5 mm. Critical distance r/2 = 3.75 mm. r/h = 2.88. Every rest edge is h, so the mean edge is h. |
| Filter | Unchanged: skip incident primitives, and skip one-ring-adjacent targets beyond 2.4 mm. |
| Detectors | Exact BVH8 (refit and query at every search) with K = 4, 8, 16. Exact grid hash (Metal keeps an exact Top-4). STNC-Hash stride 1 and 2, and STNC-Meshlet default, high recall and direct spatial discovery, each with K = 4 and 8. Split searches with 4 + 4 slots for Hash and Meshlet. Newton's own detector returns every pair in range with its one-ring filter off, using 512 rows so that none overflow. |
| Motion per search | VBD caps displacement between searches at 0.5 × 0.85 × r = 3.19 mm = **0.425 r**. Sheet B moves exactly this far in each substep, a realized 1.91 m/s. The two searches inside a substep see the same positions for B, and A moves by at most 0.03 mm. The 3 m/s start only ensures that the cap is reached. |
| Overflow | No detector reported more pairs than its output capacity, and no solver row dropped a contact after any search, in any run. Newton's own detector, with its default of 128 rows, dropped 1,577,860 entries over the 60 searches of three frames (and still did not cross); the reference runs use 512 rows and drop none. |

## First divergence

Positions are bit-identical in every arm through search 6. That is the second search of substep 2. The first difference is at search 7. "Within r" counts every pair between the sheets that the frozen filter keeps. Nothing lies within the 2 mm contact distance before search 7.

| Search | Mean height of B above A (mm) | Closest pair between the sheets (mm) | Pairs between the sheets within r, VT / EE | Emitted by exact BVH8 K=4, VT / EE | Emitted by exact BVH8 K=8, VT / EE | BVH8 K=4 Top-4 recall, VT / EE, one step and three steps |
|---:|---:|---:|---:|---:|---:|---|
| 3 | 5.65 | 5.649 | 63,299 / 157,379 | 0 / 24 | 0 / 334 | 100% / 100%, 100% / 100% |
| 4 | 5.62 | 5.621 | 63,894 / 158,791 | 0 / 24 | 0 / 334 | 100% / 100%, 100% / 100% |
| 5 | 2.46 | 2.459 | 113,534 / 274,815 | 231 / 343 | 4,374 / 5,979 | 100% / 100%, 100% / 100% |
| 6 | 2.44 | 2.432 | 113,769 / 275,361 | 231 / 343 | 4,374 / 5,980 | 100% / 100%, 100% / 100% |
| 7 | K=4: −0.48; K=8: +0.48 | | | | | |

Critical recall is also 100% for VT and EE at every search, in both windows. The 231 VT pairs at search 5 belong to vertices on the sheet borders, which have fewer in-plane neighbours. The rest of sheet B passes through the interior of A.

**Never qualified, not missed.** [`trace.py`](trace.py) collects every pair whose coplanarity volume changes sign between searches 6 and 7 in the K=4 run: 1,401 vertex–triangle and 4,473 edge–edge pairs. That gives 1,401 query vertices and 2,145 owner edges, the lower edge ID owning an EE pair. At search 6 it asks which lists hold an entry from the other sheet.

| At search 6 | VT queries with an entry from the other sheet | EE owners |
|---|---:|---:|
| Frozen oracle Top-4 | **0 / 1,401** (all 5,604 slots on the query's own sheet) | **5 / 2,145** (8,575 of 8,580 slots) |
| Frozen oracle Top-8 | 1,401 | 2,134 |
| Every filtered pair within r | 1,401 | 2,145 |
| Exact BVH8, K=4 / 8 / 16 | 0 / 1,401 / 1,401 | 5 / 2,134 / 2,145 |
| Exact grid hash (Top-4) | 0 | 5 |
| STNC-Hash stride 1, K=4 / 8 | 3 / 1,401 | 5 / 2,137 |
| STNC-Hash stride 2, K=4 / 8 | 33 / 1,377 | 5 / 2,133 |
| STNC-Meshlet, K=4 / 8 | 0 / **0** | 0 / **0** |
| STNC-Meshlet with direct spatial discovery, K=4 / 8 | 0 / 1,401 | 5 / 2,134 |
| Split searches, 4 + 4 slots: Hash stride 1, Hash stride 2, Meshlet | 1,401 each | 2,145 each |

Exact BVH8 at K=4 matches the oracle's Top-4 exactly: the pair was never in the target. At K=8, BVH8 and both Hash strides list the other sheet almost everywhere the oracle's Top-8 does. Since every crossing vertex has a pair from the other sheet within r, an exact other-sheet-only Top-4 would hold one for all 1,401, and the three split searches do. Default Meshlet lists the other sheet nowhere, even at K=8, so its failure there is a **miss**. These counts are from one recording at 349383f.

**Where Meshlet's K=8 miss comes from.** [`reuse.py`](reuse.py) feeds the recorded positions of searches 0 to 6 to fresh detectors and counts the crossing vertices that list the other sheet at search 6.

| Detector, K=8 | In order, searches 0 to 6 | Cold at 6 | Reset before 4 | Reset before 5 | Reset before 6 |
|---|---:|---:|---:|---:|---:|
| STNC-Meshlet | **0** | 1,401 | 0 | 1,401 | 1,401 |
| STNC-Meshlet high recall | **0** | 1,401 | 0 | 1,401 | 1,401 |
| STNC-Meshlet, direct spatial discovery | 1,401 | 1,401 | 1,401 | 1,401 | 1,401 |
| Exact BVH8 | 1,401 | 1,401 | 1,401 | 1,401 | 1,401 |

A cold detector at search 6 lists the other sheet for all 1,401 vertices, and so does one reset before search 5. Reset before search 4, it lists none, the same as the run in order. So no full discovery ran at search 5 or 6. The last one ran at search 3 or 4, which see nearly the same positions. The 0.45 r cumulative trigger points to search 3, but the GPU flag was not read. The sheets are then 5.6 mm apart, and the other sheet is in range but outside the exact Top-8 (exact BVH8 K=8 lists no VT pair from it at searches 3 and 4, [`trace.csv`](trace.csv)). The substep to search 5 moves sheet B by 0.425 r. That is below both 0.45 r motion triggers in `MeshletKnn.metal`, per step and since that discovery. So searches 5 and 6 only re-verify and expand cached lists that hold no entry from the other sheet. This is the reuse-window miss that #205 measured on two closing triangles (two steps of 0.22 r), here after one step. The opt-in spatial mode also refreshes when a vertex moves more than r/8 relative to a common anchor vertex. Sheet B moves 0.425 r relative to sheet A, so that check should fire at search 5. The GPU flag was not read here, but the lists at search 6 hold the other sheet.

The first crossing found by `verify.py` is edge 7 of A (vertices 2–30), which crosses triangle 1782 of B by search 7. The pair was 2.436 mm apart at search 6. All 414 edge–triangle crossings at the end of the frame are between the two sheets.

## Closed loop

Three frames per run at 349383f, three repeats per detector and nine for STNC-Hash, which varies from run to run. A run counts as crossing if any edge passes through a triangle at the end of a frame (the `closed_loop.py` count), **or** if a vertex sweeps through a triangle of the other sheet between two searches. For the second test, the sign of the coplanarity volume must change and the contact must fall strictly inside the triangle at the bisected root. The second test is needed because a flat sheet can pass completely through the other within one substep. It then leaves no edge crossing at the end of the frame. Default Meshlet did this in the one-frame recordings, at both K=4 and K=8: 0 crossings at the frame end, 1,632 swept.

| Detector | Runs crossing | Vertices swept through the other sheet | Frame-end crossings | First swept search |
|---|---:|---:|---:|---:|
| Exact BVH8, K=4 | 3/3 | 1,401 | 414 | 7 |
| Exact grid hash (Top-4) | 3/3 | 1,400–1,401 | 412 | 7 |
| Exact BVH8, K=8 | **0/3** | 0 | 0 | – |
| Exact BVH8, K=16 | 0/3 | 0 | 0 | – |
| Newton, every pair, no 1-ring filter | 0/3 | 0 | 0 | – |
| STNC-Hash stride 1, K=4 | 9/9 | 1,376–1,395 | 412–482 | 7 |
| STNC-Hash stride 1, K=8 | 5/9 | 0–3 | 0–20 | 7 |
| STNC-Hash stride 2, K=4 | 9/9 | 1,300–1,352 | 753–948 | 7 |
| STNC-Hash stride 2, K=8 | 9/9 | 35–64 | 226–382 | 7 |
| STNC-Meshlet, K=4 | 3/3 | 2,939 | 291 | 7 |
| STNC-Meshlet, K=8 | 3/3 | 2,810–2,812 | 301–304 | 7 |
| STNC-Meshlet high recall, K=4 | 3/3 | 2,937 | 294–295 | 7 |
| STNC-Meshlet high recall, K=8 | 3/3 | 2,805–2,806 | 301 | 7 |
| STNC-Meshlet direct spatial discovery, K=4 | 3/3 | 1,401 | 414 | 7 |
| STNC-Meshlet direct spatial discovery, K=8 | **0/3** | 0 | 0 | – |
| Split, 4 + 4 slots: Hash stride 1 | **0/9** | 0 | 0 | – |
| Split, 4 + 4 slots: Hash stride 2 | 0/9 | 0 | 0 | – |
| Split, 4 + 4 slots: Meshlet | 0/3 | 0 | 0 | – |
| Split, 4 + 4 slots: Meshlet high recall | 0/3 | 0 | 0 | – |
| No self-contact | 3/3 | – | 48 | – |

Every detector crosses at K=4 on the same positions. Meshlet with direct spatial discovery behaves like exact BVH8: it crosses at K=4 with the same counts and stays clean at K=8. Hash cuts the swept count to at most 3 at stride 1 (5 of 9 runs) and to 35–64 at stride 2, against about 1,300 at K=4. In the one-frame recordings, each vertex that Hash K=8 let through (2 at stride 1, 66 at stride 2) listed other-sheet triangles at search 6, but not the one it passed through, the nearest, 2.44 mm away. Why Hash misses that triangle is not isolated. Default and high-recall Meshlet do not improve at K=8, consistent with the reuse-window miss above. Separate same-sheet and other-sheet searches keep the sheets apart for every detector that supports them. They give each vertex four slots for the other sheet, eight in total.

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
- STNC-Hash's VT Top-4 recall is below 100% on this mesh even before contact: 86–96% at stride 1 and 78–91% at stride 2 in the one-frame recordings, searches 2–6, because it does not always find all six ties. The 100% score therefore applies to exact BVH8, not to Hash or Meshlet (97% at searches 5 and 6). At the 1,401 vertices that cross, Hash's lists at search 6 are nearly as blind as the oracle's: only 3 (stride 1) and 33 (stride 2) hold an entry from the other sheet.
- **The split helps here because the sheets are separate bodies.** A single sheet folding onto itself is one body, so both layers would compete in the same-body search, where the same 0.866 h ties fill the list. That case was not run. The split runs use eight slots in total per query, so they compare with global K=8, not K=4.
- Meshlet's direct spatial discovery does not help at K=4. There, like exact BVH8, it lists nothing from the other sheet for the crossing vertices, because the exact Top-4 holds nothing from it.
- The scene is flat on flat with prescribed starting motion. Air drag is absent, and B reaches VBD's displacement cap. It shows that the event can occur at a plausible speed, not how often it occurs in practice. All runs used one machine. Exact BVH8 gave the same counts in every repeat, and its recorded positions agree exactly between runs through search 7. They also match the earlier recording at 3354b1c. The exact grid hash varied by one swept vertex (1,400–1,401). After the crossing, positions drift by small amounts between runs. A likely cause, not isolated, is a different pair order changing the solver's floating-point sums. Repeat ranges are given for the other detectors.
