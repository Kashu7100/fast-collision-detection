# Independent Metal environments

Metal counterpart of the [CUDA multi-environment baseline](../README.md) for
[#151](https://github.com/LuckyIYI/fast-collision-detection/issues/151). It runs the same
lockstep batch on Apple GPUs: one `FastCollisionEngine` per world, each with a copy of the
same rest topology and its own temporal state, positions, counters and output arrays.
Worlds are never merged into one mesh, so no world can see another world's primitives.
It runs the six modes of the default CUDA sweep. Outside the sweep, `hash-shared` and
`fast-shared` create worlds 1… with `FastCollisionEngine(cloning:)`, the Metal counterpart of
`fcd_cuda_clone` (#200), so all worlds share one copy of the read-only ST-kNN topology
([Shared ST-kNN topology](#shared-st-knn-topology)). This is the independent-engine
baseline: nothing is batched across worlds inside the detector. The CUDA world-batched ST-kNN
paths are measured separately in [lockstep worlds](../worlds.md) and
[independent world resets](../world_steps.md).

## Results on Apple M5

Apple M5 (10-core GPU, 32 GB unified memory), macOS 26.5.1, Swift 6.3.3, detector revision
`349383f` (`main` on 2026-12-14). Each point ran in a fresh process after a 3 s pre-heat. The
full sweep ran three times and the latency-bound points (up to 16 worlds) five times.
[`results.csv`](results/m5/results.csv) keeps, for each point, the round with the median batch
time and passes `summarize.py`. [`tables.md`](results/m5/tables.md) has every table below and
more (repeatability, host/GPU split, batching variants at 256 worlds, isolation, and every point
against `fff2efb`). The [earlier run at `fff2efb`](#earlier-run-at-fff2efb) also has the
cold-start comparison, all batching variants, the encoder timeline and larger batches. These are
Metal numbers on one laptop-class GPU and are not comparable with the CUDA table.

### 256 worlds

| Vertices | Mode | 1 queue (ms) | 8 queues (ms) | Speedup | World steps/s | ms/world | MiB/world |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 15.504 | 9.315 | 1.66× | 27,482 | 0.0364 | 2.85 |
| 2,048 | fast | 13.469 | 7.891 | 1.71× | 32,441 | 0.0308 | 2.87 |
| 2,048 | meshlet | 11.640 | 5.911 | 1.97× | 43,312 | 0.0231 | 3.64 |
| 2,048 | bvh | 15.403 | 11.979 | 1.29× | 21,372 | 0.0468 | 3.16 |
| 2,048 | amort | 10.912 | 7.775 | 1.40× | 32,925 | 0.0304 | 4.85 |
| 2,048 | grid | 44.851 | 33.019 | 1.36× | 7,753 | 0.1290 | 5.92 |
| 8,192 | hash | 38.178 | 29.033 | 1.32× | 8,818 | 0.1134 | 10.02 |
| 8,192 | fast | 32.315 | 25.005 | 1.29× | 10,238 | 0.0977 | 10.04 |
| 8,192 | meshlet | 23.610 | 15.140 | 1.56× | 16,909 | 0.0591 | 12.91 |
| 8,192 | bvh | 52.339 | 45.056 | 1.16× | 5,682 | 0.1760 | 11.16 |
| 8,192 | amort | 32.952 | 29.405 | 1.12× | 8,706 | 0.1149 | 17.85 |
| 8,192 | grid | 157.956 | 144.715 | 1.09× | 1,769 | 0.5653 | 22.43 |

### Scaling

World-steps/s by number of worlds, with min(worlds, 8) queues as in the CUDA figure.

| Vertices | Mode | 1 | 4 | 16 | 64 | 256 | MiB/world at 1 / 4 / 16 / 64 / 256 |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 5.2k | 13.6k | 22.6k | 26.7k | 27.5k | 4.1 / 3.2 / 2.9 / 2.9 / 2.9 |
| 2,048 | fast | 5.3k | 15.1k | 26.2k | 31.4k | 32.4k | 8.1 / 4.2 / 3.2 / 2.9 / 2.9 |
| 2,048 | meshlet | 5.6k | 17.2k | 33.0k | 42.6k | 43.3k | 8.9 / 4.9 / 3.9 / 3.7 / 3.6 |
| 2,048 | bvh | 5.0k | 11.0k | 17.9k | 20.2k | 21.4k | 4.4 / 3.5 / 3.2 / 3.2 / 3.2 |
| 2,048 | amort | 9.7k | 19.3k | 27.6k | 31.8k | 32.9k | 6.1 / 5.1 / 4.9 / 4.9 / 4.8 |
| 2,048 | grid | 3.3k | 6.1k | 7.3k | 7.6k | 7.8k | 7.2 / 6.2 / 6.0 / 5.9 / 5.9 |
| 8,192 | hash | 3.6k | 6.1k | 7.7k | 8.6k | 8.8k | 11.3 / 10.3 / 10.1 / 10.0 / 10.0 |
| 8,192 | fast | 4.0k | 7.0k | 9.2k | 10.1k | 10.2k | 15.3 / 11.3 / 10.3 / 10.1 / 10.0 |
| 8,192 | meshlet | 4.6k | 10.9k | 15.5k | 16.7k | 16.9k | 18.1 / 14.2 / 13.2 / 13.0 / 12.9 |
| 8,192 | bvh | 3.0k | 4.5k | 5.3k | 5.6k | 5.7k | 12.4 / 11.5 / 11.2 / 11.2 / 11.2 |
| 8,192 | amort | 5.5k | 7.4k | 8.2k | 8.6k | 8.7k | 19.1 / 18.1 / 17.9 / 17.9 / 17.9 |
| 8,192 | grid | 1.3k | 1.7k | 1.9k | 1.9k | 1.8k | 23.7 / 22.7 / 22.5 / 22.4 / 22.4 |

Cells are world-steps/s (ms/world = 1 / throughput). Memory is peak sampled MiB / worlds.

![Metal batch time and throughput vs worlds](results/m5/multi_env_m5.png)

### Since `fff2efb`

The same harness, machine and protocol on both revisions. Ratios are world-steps/s on `349383f`
over `fff2efb`, medians over rounds. `main`'s Metal changes in between include STNC-Meshlet
(#183, #231, #249), BVH8 (#240) and ST-kNN (#253) work; this table gives their combined effect on
this workload, not each change's. Grid hash runs the same code on both revisions (`GridHash.metal`,
the shared distance helper it calls and its Swift path are unchanged), so its rows show the drift
between the two sessions.

| Vertices | Mode | 1 queue at 256 | 1 | 4 | 16 | 64 | 256 | World steps/s at 256 here / `fff2efb` | MiB/world at 256 here / `fff2efb` |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 1.05× | 1.03× | 1.01× | 1.01× | 1.04× | 1.04× | 27.5k / 26.4k | 2.85 / 2.85 |
| 2,048 | fast | 1.05× | 1.03× | 1.00× | 0.99× | 1.04× | 1.05× | 32.4k / 31.0k | 2.87 / 2.87 |
| 2,048 | meshlet | 1.25× | 1.07× | 1.05× | 1.20× | 1.31× | 1.28× | 43.3k / 33.8k | 3.64 / 3.75 |
| 2,048 | bvh | 1.11× | 1.06× | 1.04× | 1.06× | 1.08× | 1.11× | 21.4k / 19.2k | 3.16 / 3.16 |
| 2,048 | amort | 1.07× | 1.08× | 0.99× | 1.04× | 1.11× | 1.11× | 32.9k / 29.6k | 4.85 / 4.85 |
| 2,048 | grid | 1.04× | 1.05× | 1.00× | 0.99× | 1.02× | 1.03× | 7.8k / 7.5k | 5.92 / 5.92 |
| 8,192 | hash | 1.04× | 1.03× | 1.00× | 1.01× | 1.01× | 1.03× | 8.8k / 8.6k | 10.02 / 10.02 |
| 8,192 | fast | 1.04× | 1.02× | 0.97× | 1.00× | 1.00× | 1.01× | 10.2k / 10.1k | 10.04 / 10.04 |
| 8,192 | meshlet | 1.29× | 1.12× | 1.20× | 1.31× | 1.33× | 1.36× | 16.9k / 12.5k | 12.91 / 13.36 |
| 8,192 | bvh | 1.12× | 1.11× | 1.08× | 1.11× | 1.10× | 1.10× | 5.7k / 5.2k | 11.16 / 11.16 |
| 8,192 | amort | 1.11× | 1.11× | 1.06× | 1.07× | 1.10× | 1.11× | 8.7k / 7.9k | 17.85 / 17.85 |
| 8,192 | grid | 0.86× | 1.02× | 0.99× | 0.99× | 0.99× | 0.93× | 1.8k / 1.9k | 22.43 / 22.43 |

World-count columns use min(worlds, 8) queues. Each side is its results.csv (median round per point).

### Findings

- **STNC-Meshlet leads at both sizes, by a wider margin than at `fff2efb`.** At 256 worlds and
  8 queues it reaches 43.3k world-steps/s with 2,048 vertices (next: BVH8 amortized and
  STNC-Hash fast, both 32–33k) and 16.9k with 8,192 vertices (next: fast, 10.2k). That is
  1.28× and 1.36× its `fff2efb` rate, with 0.11 and 0.45 MiB less per world. BVH8 exact and
  amortized gained 1.10–1.11×. Grid hash, whose code did not change, measures the drift between
  the two sessions: 0.99–1.05× at every point except 256 × 8,192 (0.93× with 8 queues, 0.86×
  with one), which this run does not explain. STNC-Hash and fast (1.01–1.05× at 256 worlds) are
  within that drift.
- **Throughput still levels off by 64 worlds.** From 64 to 256 worlds no mode gains more than 6%
  (BVH8 at 2,048 vertices), and grid hash at 8,192 vertices loses 6%.
- **Packing many encoders into one command buffer costs more than the queue count.** Eight
  queues beat one by 1.29–1.97× at 2,048 vertices and 1.09–1.56× at 8,192. Host encoding
  takes 3–8 µs per world. With one queue the GPU starts only after the whole batch is encoded
  (1.1–2.4 ms at 256 worlds) and then stays busy longer than with eight queues (GPU span 13.6 vs
  9.0 ms for STNC-Hash and 9.4 vs 5.5 ms for STNC-Meshlet at 256 × 2,048).
  A two-round slice at 256 worlds on this revision agrees with the full variant grid from
  `fff2efb`: one command buffer per world on a *single* queue (`cb-per-world`) gets within 6% of
  eight queues (0.94–1.02×). The `interleaved` prototype records each world's commands, then
  replays all worlds of a queue stage by stage into one encoder, with one barrier per stage
  instead of one per stage per world; worlds keep separate engines and buffers. At 2,048
  vertices it reaches 1.34× (STNC-Hash, 36.5k) and 1.39× (STNC-Meshlet, 61.4k) the throughput
  of eight queues, with 29–36% less GPU busy time, but at 8,192 vertices 0.73× and 0.97×. It
  remains a lead for small meshes, not a default.
- **Memory reconciles to the buffers.** The per-world slope of the sweep's peak matches the audit's
  buffer total within 0.01 MiB for every mode, so all per-world memory is the engine's buffers plus
  the caller's arrays. One shared copy of the read-only topology would save 3–17%
  (STNC-Meshlet 16–17%, ST-kNN 12–14%, BVH8 5–9%, grid 3%): 50–547 MiB at 256 worlds.
  Buffers the selected backend never binds hold 23–67%; that is the Metal side of what #155 did
  for CUDA. Both together would take STNC-Meshlet at 8,192 vertices from 12.89 to 3.30 MiB per
  world. The engine now builds each backend's buffers on first use, which removes that 23–67%:
  STNC-Meshlet at 8,192 vertices goes from 12.89 to 5.45 MiB per world on an Apple M5
  (`run.sh meshlet 64 2 1 --audit audit.csv` before and after that change). For ST-kNN,
  `FastCollisionEngine(cloning:)` now also shares the read-only topology: 2.19 → 1.85 MiB per
  world at 2,048 vertices and 7.43 → 6.06 at 8,192 ([below](#shared-st-knn-topology)). Since `fff2efb` the audit found the same buffers in the same classes; only three of
  STNC-Meshlet's reordered topology tables halved in size, so its topology share fell from 19%.
- **Worlds stay isolated.** BVH8 (exact and amortized) returns pair sets identical to
  single-world replays in every sampled world and batching variant, `interleaved` included.
  ST-kNN, STNC-Meshlet and grid hash differ from a replay by about as much as two replays differ
  from each other, or two worlds that got the same frames in the same batch (VT 0–0.04%, EE
  0.09–4.3% of pairs). No sampled output has duplicate pairs (270 sampled worlds in 54 batches).

### Memory per world

| Vertices | Mode | Topology | RO scratch | State | Unbound | Caller I/O | Sum | Sweep slope | Topology share | Unbound share | Left per world |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 0.34 | 0.03 | 1.53 | 0.66 | 0.28 | 2.84 | 2.84 | 12% | 23% | 1.84 |
| 2,048 | fast | 0.34 | 0.03 | 1.53 | 0.66 | 0.28 | 2.84 | 2.84 | 12% | 23% | 1.84 |
| 2,048 | meshlet | 0.59 | 0.00 | 0.56 | 2.19 | 0.28 | 3.62 | 3.62 | 16% | 60% | 0.85 |
| 2,048 | bvh | 0.26 | 0.03 | 0.45 | 2.13 | 0.28 | 3.15 | 3.15 | 8% | 67% | 0.77 |
| 2,048 | amort | 0.26 | 0.06 | 0.61 | 2.88 | 1.03 | 4.84 | 4.84 | 5% | 59% | 1.70 |
| 2,048 | grid | 0.20 | 0.38 | 3.03 | 2.03 | 0.28 | 5.91 | 5.92 | 3% | 34% | 3.69 |
| 8,192 | hash | 1.38 | 0.09 | 4.86 | 2.59 | 1.09 | 10.02 | 10.02 | 14% | 26% | 6.05 |
| 8,192 | fast | 1.38 | 0.09 | 4.86 | 2.59 | 1.09 | 10.02 | 10.02 | 14% | 26% | 6.05 |
| 8,192 | meshlet | 2.14 | 0.00 | 2.21 | 7.44 | 1.09 | 12.89 | 12.89 | 17% | 58% | 3.30 |
| 8,192 | bvh | 1.01 | 0.13 | 1.74 | 7.19 | 1.09 | 11.16 | 11.16 | 9% | 64% | 2.96 |
| 8,192 | amort | 1.01 | 0.25 | 2.36 | 10.16 | 4.06 | 17.84 | 17.85 | 6% | 57% | 6.67 |
| 8,192 | grid | 0.75 | 1.48 | 12.28 | 6.81 | 1.09 | 22.42 | 22.43 | 3% | 30% | 14.86 |

Sum = every buffer the engine holds plus the caller's arrays; sweep slope = (peak at 256 worlds, 8 queues − peak at 1 world) / 255 from results.csv. The shares are of Sum: what one shared topology copy would save, the share held in buffers this backend never bound (another backend's workspace and topology, original-order adjacency copies, the engine's standalone I/O buffers), which lazy allocation would save, and what would remain per world with both. RO scratch (overflow lists, queues, indirect arguments, flags) stayed unchanged in this rollout but can be written in others, so it stays per world.

### Shared ST-kNN topology

`hash-shared` and `fast-shared` have the settings of `hash` and `fast`, but worlds 1… are
`FastCollisionEngine(cloning:)` world 0, as in #200's CUDA modes of the same names. All worlds
bind world 0's reordered faces and edges, face-edge and vertex-face maps and the four adjacency
tables, plus the Morton permutations on meshes ST-kNN remaps and the body labels when there are
any. Each world keeps
its own hash table, candidate and reverse lists, long-edge queue, packed geometry, positions and
outputs. Apple M5 as above, on `06f98e3` plus this change; 256 worlds, five rounds. Each round
ran the 16 points in a shuffled order, each in a fresh process after a 3 s pre-heat; cells are
medians over rounds.

| Vertices | Mode | 1 queue (ms) | 8 queues (ms) | World steps/s, 8 queues | MiB/world | Saved |
|---:|:---|---:|---:|---:|---:|---:|
| 2,048 | hash → hash-shared | 15.512 → 14.939 | 9.243 → 9.143 | 27.7k → 28.0k | 2.19 → 1.85 | 15.6% |
| 2,048 | fast → fast-shared | 13.529 → 13.120 | 7.885 → 7.720 | 32.5k → 33.2k | 2.21 → 1.87 | 15.5% |
| 8,192 | hash → hash-shared | 38.427 → 37.522 | 28.571 → 27.754 | 9.0k → 9.2k | 7.43 → 6.06 | 18.4% |
| 8,192 | fast → fast-shared | 32.308 → 31.317 | 24.422 → 23.692 | 10.5k → 10.8k | 7.44 → 6.07 | 18.4% |

- **Memory.** The 8,192-vertex batch peaks at 1,551 instead of 1,902 MiB. The audit (worlds 1
  and 2 of a 4-world batch for the shared modes) puts the topology at 0.34 MiB (2,048 vertices)
  and 1.38 MiB (8,192) per world in `hash` and `fast`, and the clones hold all of it once: per
  world they keep 1.84 and 6.05 MiB, which with the held-once tables spread over 256 worlds is
  within 0.01 MiB of the peaks above. The read-only scratch the audit lists (`indirectArgs`,
  `longEdgeQueue`) stays per world: kernels write it, but this scene has no long edges.
- **Time.** No point is slower. Medians are 1.1–3.7% lower, but only three points are lower in
  all five rounds (2,048 `hash`, 1 queue; 8,192 `fast`, 1 and 8 queues; exact Mann–Whitney
  p = 0.008); the other five have p ≥ 0.095. Mean pairs per world step are identical.
- **Isolation.** `--check` at 256 worlds on 8 queues, both sizes: clones differ from single-world
  replays (VT 0.01–0.03%, EE 1.1% of pairs) about as much as independent worlds do (0.02%,
  0.9–1.0%) and as two worlds that got the same frames in the same batch (EE 1.0–1.2%). No
  sampled output has duplicate pairs.

Results: [`results/m5_shared/`](results/m5_shared) (`rounds.csv` every round, `audit.csv`,
`check.csv`); `python3 bench/multi_env/metal/analyze.py shared bench/multi_env/metal/results/m5_shared`
prints these tables with p-values.

### Earlier run at `fff2efb`

[`results/m5_fff2efb`](results/m5_fff2efb/tables.md) is the first run of this harness, on the
same machine with the same protocol, at detector revision `fff2efb` (2026-12-11). It is the only
run with the cold-start comparison, all batching variants at 16–256 worlds, the encoder timeline,
the encoder-path A/B and 1,024 × 2,048 / 512 × 8,192 batches. The findings below are from that
revision; the [comparison above](#since-fff2efb) shows how far its absolute numbers have moved.

- **Cold start matters only for small batches.** Without the pre-heat, i.e. with #152's
  protocol, a single world ran 2.4–3.1× slower and its GPU span was 4.0–4.7× longer for the same
  work, which points to clocks that never ramp up within the five rollouts. At 16 worlds the
  2,048-vertex points were 1.1–2.1× slower. At 16 worlds with 8,192 vertices and at 256 worlds
  the difference was within 3% ([table](#cold-start-at-fff2efb)).
- **Encoder timeline.** Encoder timestamps, taken in a separate pass after the timed rollouts,
  never showed more than two worlds' encoders on the GPU at once, with one queue or eight. That
  pass ran faster than the timed rollouts of the same process: at 256 worlds 1.12–1.84× as fast
  with one queue; with eight queues 1.25–1.27× for STNC-Meshlet and 0.94–0.99× for hash and
  BVH8. Attaching the same timestamps during the timed rollouts (`sampled`, three rounds)
  accounted for 1.10–1.39× with one queue and nothing with eight; an `MTLComputePassDescriptor`
  alone changed nothing. The rest is unexplained, so the timeline's absolute times describe that
  pass, not the CSV rows.
- **Larger batches.** One round at 1,024 × 2,048 and 512 × 8,192 gave the same per-world rate
  and memory as 256 worlds (hash 27.1k and meshlet 34.4k; hash 8.7k and meshlet 12.5k).
- **62a63a2.** A three-round check on `62a63a2` (#183 and #147) already ran STNC-Meshlet 1.13×
  (256 × 2,048) and 1.21× (256 × 8,192) faster than `fff2efb`
  ([`rounds_62a63a2.csv`](results/m5_fff2efb/rounds_62a63a2.csv)).

#### Cold start at `fff2efb`

| Vertices | Mode | Worlds | Queues | Cold ms | Pre-heated ms | Cold / pre-heated | Cold slowest rollout ms | GPU span cold / pre-heated |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 1 | 1 | 0.499 | 0.198 | 2.52× | 0.518 | 4.74× |
| 2,048 | hash | 16 | 1 | 2.103 | 1.442 | 1.46× | 3.265 | 1.42× |
| 2,048 | hash | 16 | 8 | 1.335 | 0.714 | 1.87× | 1.536 | 2.02× |
| 2,048 | hash | 256 | 1 | 15.978 | 16.233 | 0.98× | 16.175 | 0.96× |
| 2,048 | hash | 256 | 8 | 9.578 | 9.700 | 0.99× | 9.669 | 0.97× |
| 2,048 | meshlet | 1 | 1 | 0.466 | 0.190 | 2.45× | 0.484 | 4.70× |
| 2,048 | meshlet | 16 | 1 | 1.223 | 1.078 | 1.13× | 3.774 | 1.14× |
| 2,048 | meshlet | 16 | 8 | 1.220 | 0.581 | 2.10× | 1.241 | 2.41× |
| 2,048 | meshlet | 256 | 1 | 14.209 | 14.521 | 0.98× | 15.066 | 0.96× |
| 2,048 | meshlet | 256 | 8 | 7.451 | 7.585 | 0.98× | 7.505 | 0.97× |
| 8,192 | hash | 1 | 1 | 0.872 | 0.284 | 3.07× | 0.883 | 4.03× |
| 8,192 | hash | 16 | 1 | 2.604 | 2.629 | 0.99× | 2.666 | 1.00× |
| 8,192 | hash | 16 | 8 | 2.095 | 2.090 | 1.00× | 2.108 | 1.00× |
| 8,192 | hash | 256 | 1 | 39.750 | 39.808 | 1.00× | 39.954 | 1.00× |
| 8,192 | hash | 256 | 8 | 28.961 | 29.916 | 0.97× | 29.937 | 0.99× |
| 8,192 | meshlet | 1 | 1 | 0.685 | 0.243 | 2.82× | 0.701 | 4.43× |
| 8,192 | meshlet | 16 | 1 | 2.035 | 1.967 | 1.03× | 2.091 | 1.00× |
| 8,192 | meshlet | 16 | 8 | 1.358 | 1.356 | 1.00× | 1.363 | 1.00× |
| 8,192 | meshlet | 256 | 1 | 30.268 | 30.377 | 1.00× | 30.662 | 1.00× |
| 8,192 | meshlet | 256 | 8 | 20.326 | 20.561 | 0.99× | 20.671 | 1.00× |

Cold and pre-heated values are medians over rounds of the median rollout. "Slowest rollout" is the median over rounds of the slowest of five rollouts.

## Reproduce

From the repository root on an Apple Silicon Mac with Xcode command-line tools:

```sh
bash bench/multi_env/metal/run.sh > sweep.csv           # same points as the CUDA sweep
python3 bench/multi_env/summarize.py sweep.csv          # the CUDA validator accepts it unchanged
# Repeated rounds, as in results/m5: per point, keep the round with the median batch time
for r in 1 2 3; do MEV_EXTRA=extra_r$r.csv bash bench/multi_env/metal/run.sh > sweep_r$r.csv; done
python3 bench/multi_env/metal/analyze.py rounds sweep_r1.csv sweep_r2.csv sweep_r3.csv > rounds.csv
python3 bench/multi_env/metal/analyze.py median rounds.csv > results.csv
MEV_PREHEAT_MS=0 bash bench/multi_env/metal/run.sh > cold.csv   # #152's protocol exactly (no pre-heat)
# One point: mode, side length in vertices, worlds, command queues, then options
bash bench/multi_env/metal/run.sh meshlet 64 256 8 --extra extra.csv
bash bench/multi_env/metal/run.sh hash 32 64 1 --variant interleaved --extra variants.csv
bash bench/multi_env/metal/run.sh bvh 32 2 1 --audit audit.csv        # buffer-by-buffer memory split
bash bench/multi_env/metal/run.sh hash 32 16 8 --check check.csv      # isolation spot check
bash bench/multi_env/metal/run.sh hash-shared 64 256 8 --preheat-ms 3000   # worlds 1... clone world 0
bash bench/multi_env/metal/run.sh hash-shared 32 4 1 --audit audit.csv    # audits worlds 1 and 2
bash bench/multi_env/metal/run.sh hash 32 64 8 --preheat-ms 3000 --counters counters.csv --trace trace.csv
python3 bench/multi_env/metal/analyze.py profile counters.csv trace.csv > profile.csv
python3 bench/multi_env/metal/analyze.py results_dir [earlier_results_dir]   # Markdown tables
```

Single points default to no pre-heat, as in #152. Add `--preheat-ms 3000` to match the sweep.

`run.sh` builds a scratch SwiftPM package under `$TMPDIR` that depends on this checkout's
`FastCollision` library by path and compiles [`bench/scenes.hpp`](../../scenes.hpp) through a
small C shim, so meshes and frames come from the same generator as the CUDA harness. Nothing in
`Sources/`, `core/` or `Package.swift` changes, and the harness uses only the library's public
`encodeDetect(encoder:…)` API. Each point runs in a fresh process. Before each point the
runner waits while other GPU benchmarks run and until `ioreg` reports the GPU below 25% busy
(environment variables at the top of [`run.sh`](run.sh)).
`STREAMS` is the number of `MTLCommandQueue`s, so the CSV keeps the CUDA column names.

## Measurement boundaries

- **Input.** Identical to the CUDA sweep: two-layer shear from the shared generator, spacing
  0.6/63 m, gap 4.5 mm, radius 7.5 mm, side lengths 32 and 64 (2,048 and 8,192 vertices).
  World *i* starts at step *i* modulo 8. Mean VT/EE counts equal the CUDA CSV's at 80 of 108
  points and are within 0.006% at the rest (27 ST-kNN points, whose output varies run to run, and
  the EE mean of one meshlet point).
- **Batch.** Each step uploads positions into every world's shared-storage buffer, then
  starts the clock. With *Q* queues, world *i* goes to queue *i* mod *Q*. Each queue gets one
  command buffer per step with one concurrent compute encoder per world, and is committed as
  soon as its worlds are encoded. Engines are created with a shared queue and reset at the
  start of each rollout.
- **Timing.** Five rollouts per process. Each resets every detector, warms up six steps and
  times 24 steps, including amortized skips. `batch_ms` runs from the host clock just before
  the first world is encoded to the latest `gpuEndTime`. Both use the same uptime clock.
  Like the CUDA interval, it includes host encoding, submission latency and GPU idle gaps,
  but not uploads, readback or completion callbacks. A skipped BVH8 step commits nothing,
  and its time is the host encoding time. The CSV reports min/median/max of the five mean step
  times. `--extra` adds the host encoding time, the GPU span (first `gpuStartTime` to last
  `gpuEndTime`) and the GPU busy time (union of command-buffer intervals).
- **Memory.** `created_mib` is the growth of `MTLDevice.currentAllocatedSize` from after queue
  creation to after detector creation. It includes pipelines compiled by the first detector.
  `peak_sampled_mib` is the largest value sampled after caller buffers exist and after every
  step. Unlike the CUDA driver's free-memory counter, `currentAllocatedSize` is per process,
  so other GPU users cannot change it.
- **Variants.** `queues` is the batch above. `shared-encoder` puts all worlds of a queue in one
  concurrent encoder. `cb-per-world` gives each world its own command buffer on queue *i* mod
  *Q*, committed as soon as it is encoded. `threads` encodes each queue on its own CPU thread.
  `interleaved` records each world through a stand-in encoder and replays a queue's worlds stage
  by stage into one encoder, with one barrier per stage; it rejects any encoder call it does not
  record. `pass-descriptor` and `sampled` change only how encoders are created (A/B).
- **Pre-heat (departure from #152).** The default sweep runs untimed batches for 3 s in each
  process before the five rollouts (`MEV_PREHEAT_MS`, `--preheat-ms`). Without it, a single
  world on M5 took 2.4–3.1× longer in the `fff2efb` run, with 4.0–4.7× longer GPU spans, which
  is consistent with clocks that had not ramped up. `MEV_PREHEAT_MS=0` reproduces #152's
  protocol; [cold start](#cold-start-at-fff2efb) compares both.
- **Rounds and environment.** Points ran in a fresh process each, gated with `MEV_GATE_SECS=4`
  and the default 25% threshold; the gate list also held other local benchmark binaries.
  `349383f` run: the median `util_before` was 3%. 25 of 444 rows started at 25–41% because
  desktop load rose after the gate passed; 4 of them are a point's published median row, each
  within 1.6% of another round of that point. Nine points (eight
  8,192-vertex points of round 1, one of round 2) overlapped another project's GPU job, caught by
  the per-point process watch; they were dropped and rerun after it finished, and the runner
  waited for that job from then on. For about ten minutes desktop load kept the GPU above the 25%
  gate, so no timed point started then. The memory audit and isolation check measure no time and
  ran without the utilization gate.
  `fff2efb` run: in round 1 and most of round 2 the desktop kept the GPU about 20% busy before
  each point (`util_before` in `extra.csv`); later rounds started from an idle GPU. A light GPU
  user from another project overlapped the first 40 points of round 1 (2,048 vertices up to 64
  worlds) and slowed batches of 1 and 4 worlds by up to 3×; the five-round medians at those
  points skip those rows. At 16 and 64 worlds round 1 was 0.69–1.15× the other rounds' median.
- **Encoder timeline (`fff2efb` run only).** `--counters` runs one extra rollout after the timed
  ones with stage-boundary timestamps on every encoder. It never feeds the CSV row. That pass ran
  up to 1.84× faster than the timed rollouts ([earlier run](#earlier-run-at-fff2efb)), only partly
  because of the sampling, so its times describe that pass.
- **Sanity checks.** Every step checks the encode status (BVH8 amortized steps skip) and
  rejects empty or over-capacity counters for every timed world.
