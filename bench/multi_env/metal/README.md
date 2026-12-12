# Independent Metal environments

Metal counterpart of the [CUDA multi-environment baseline](../README.md) for
[#151](https://github.com/LuckyIYI/fast-collision-detection/issues/151). It runs the same
lockstep batch on Apple GPUs: one `FastCollisionEngine` per world, each with a copy of the
same rest topology and its own temporal state, positions, counters and output arrays.
Worlds are never merged into one mesh, so no world can see another world's primitives.

## Results on Apple M5

Apple M5 (10-core GPU, 32 GB unified memory), macOS 26.5.1, Swift 6.3.3, detector revision
`fff2efb`. Each point ran in a fresh process after a 3 s pre-heat. The full sweep ran three
times and the latency-bound points (up to 16 worlds) five times.
[`results.csv`](results/m5/results.csv) keeps, for each point, the round with the median batch
time and passes `summarize.py`. [`tables.md`](results/m5/tables.md) has every table below and
more (repeatability, host/GPU split, variants, encoder timeline, isolation, larger batches).
These are Metal numbers on one laptop-class GPU and are not comparable with the CUDA table.

### 256 worlds

| Vertices | Mode | 1 queue (ms) | 8 queues (ms) | Speedup | World steps/s | ms/world | MiB/world |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 16.233 | 9.700 | 1.67× | 26,392 | 0.0379 | 2.85 |
| 2,048 | fast | 14.121 | 8.270 | 1.71× | 30,956 | 0.0323 | 2.87 |
| 2,048 | meshlet | 14.521 | 7.585 | 1.91× | 33,753 | 0.0296 | 3.75 |
| 2,048 | bvh | 17.123 | 13.349 | 1.28× | 19,178 | 0.0521 | 3.16 |
| 2,048 | amort | 11.699 | 8.642 | 1.35× | 29,622 | 0.0338 | 4.85 |
| 2,048 | grid | 46.462 | 33.980 | 1.37× | 7,534 | 0.1327 | 5.92 |
| 8,192 | hash | 39.808 | 29.916 | 1.33× | 8,557 | 0.1169 | 10.02 |
| 8,192 | fast | 33.656 | 25.325 | 1.33× | 10,109 | 0.0989 | 10.04 |
| 8,192 | meshlet | 30.377 | 20.561 | 1.48× | 12,451 | 0.0803 | 13.36 |
| 8,192 | bvh | 58.798 | 49.421 | 1.19× | 5,180 | 0.1931 | 11.16 |
| 8,192 | amort | 36.685 | 32.503 | 1.13× | 7,876 | 0.1270 | 17.85 |
| 8,192 | grid | 135.740 | 133.884 | 1.01× | 1,912 | 0.5230 | 22.43 |

### Scaling

World-steps/s by number of worlds, with min(worlds, 8) queues as in the CUDA figure.

| Vertices | Mode | 1 | 4 | 16 | 64 | 256 | MiB/world at 1 / 4 / 16 / 64 / 256 |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 5.1k | 13.5k | 22.4k | 25.7k | 26.4k | 4.1 / 3.2 / 2.9 / 2.9 / 2.9 |
| 2,048 | fast | 5.2k | 15.0k | 26.4k | 30.2k | 31.0k | 8.1 / 4.2 / 3.2 / 2.9 / 2.9 |
| 2,048 | meshlet | 5.3k | 16.3k | 27.5k | 32.6k | 33.8k | 9.0 / 5.0 / 4.1 / 3.8 / 3.8 |
| 2,048 | bvh | 4.8k | 10.5k | 16.9k | 18.6k | 19.2k | 4.4 / 3.5 / 3.2 / 3.2 / 3.2 |
| 2,048 | amort | 8.9k | 19.5k | 26.5k | 28.6k | 29.6k | 6.1 / 5.1 / 4.9 / 4.9 / 4.8 |
| 2,048 | grid | 3.1k | 6.1k | 7.3k | 7.5k | 7.5k | 7.2 / 6.2 / 6.0 / 5.9 / 5.9 |
| 8,192 | hash | 3.5k | 6.1k | 7.7k | 8.5k | 8.6k | 11.3 / 10.3 / 10.1 / 10.0 / 10.0 |
| 8,192 | fast | 3.9k | 7.2k | 9.2k | 10.1k | 10.1k | 15.3 / 11.3 / 10.3 / 10.1 / 10.0 |
| 8,192 | meshlet | 4.1k | 9.1k | 11.8k | 12.6k | 12.5k | 18.6 / 14.6 / 13.7 / 13.4 / 13.4 |
| 8,192 | bvh | 2.7k | 4.2k | 4.8k | 5.0k | 5.2k | 12.4 / 11.5 / 11.2 / 11.2 / 11.2 |
| 8,192 | amort | 4.9k | 7.0k | 7.6k | 7.9k | 7.9k | 19.1 / 18.1 / 17.9 / 17.9 / 17.9 |
| 8,192 | grid | 1.3k | 1.7k | 1.9k | 1.9k | 1.9k | 23.7 / 22.7 / 22.5 / 22.4 / 22.4 |

Cells are world-steps/s (ms/world = 1 / throughput). Memory is peak sampled MiB / worlds.

![Metal batch time and throughput vs worlds](results/m5/multi_env_m5.png)

### Findings

- **Throughput levels off by 64 worlds.** From 64 to 256 worlds every mode gains at most 4%.
  At 2,048 vertices STNC-Meshlet leads (33.8k world-steps/s), then STNC-Hash fast (31.0k);
  at 8,192 vertices STNC-Meshlet leads (12.5k), then fast (10.1k). One round at 1,024 × 2,048
  and 512 × 8,192 gives the same per-world rate and memory (hash 27.1k and meshlet 34.4k;
  hash 8.7k and meshlet 12.5k).
- **Packing many encoders into one command buffer costs more than the queue count.** Eight
  queues beat one by 1.28–1.91× at 2,048 vertices and 1.01–1.48× at 8,192. Host encoding takes
  3–13 µs per world. With one queue the GPU waits for the whole batch to be encoded (1.4–2.8 ms
  before the first GPU start at 256 worlds) and then takes longer than with eight queues
  (14.3 vs 9.4 ms of GPU time for hash at 2,048 vertices). One command buffer per world on a
  *single* queue matches eight queues (`cb-per-world`, e.g. meshlet at 256 × 2,048: 35.4k vs
  34.2k, against 18.0k for one command buffer). Sharing one encoder or encoding on eight CPU
  threads changes throughput by at most 3% at 256 worlds. Encoder timestamps, taken in a
  separate pass after the timed rollouts, never show more than two worlds' encoders on the GPU at
  once, with one queue or eight. That pass ran faster than the timed rollouts of the same process,
  though. At 256 worlds (hash, meshlet and BVH8 profiled) it was 1.12–1.84× as fast with one
  queue; with eight queues it was 1.25–1.27× as fast for STNC-Meshlet (6.0 vs 7.5 ms at 2,048
  vertices) and 0.94–0.99× for hash and BVH8. Attaching the
  same timestamps during the timed rollouts (`sampled` variant, three rounds) accounts for part of
  it, 1.10–1.39× with one queue and nothing with eight. The rest is unexplained, so the timeline's
  absolute times describe that pass, not the CSV rows.
- **An interleaved encoding is the one batching change that raised throughput at 8 queues.**
  The `interleaved` prototype records each world's commands, then replays all worlds of a queue
  stage by stage into one encoder, with one barrier per stage instead of one per stage per
  world. Worlds keep separate engines and buffers. At 256 × 2,048 it reached 35.6k (hash,
  1.34×) and 48.6k (meshlet, 1.42×), with 27–34% less GPU busy time. It did not help BVH8, and
  at 8,192 vertices it was neutral or slower (hash 0.77×), so it is a lead for small meshes,
  not a default.
- **Cold start matters only for small batches** ([table](#cold-start)). Without the pre-heat,
  i.e. with #152's protocol, a single world runs 2.4–3.1× slower and its GPU span is 4.0–4.7×
  longer for the same work, which points to clocks that never ramp up within the five
  rollouts. At 16 worlds the 2,048-vertex points are 1.1–2.1× slower. At 16 worlds with 8,192
  vertices and at 256 worlds the difference is within 3%.
- **Memory reconciles to the buffer.** The per-world slope of the sweep's peak matches the
  audit's buffer total within 0.01 MiB for every mode, so all per-world memory is the engine's
  buffers plus the caller's arrays. One shared copy of the read-only topology would save
  3–19% (meshlet 19%, ST-kNN 12–14%, BVH8 5–9%, grid 3%): 50–662 MiB at 256 worlds. Buffers the
  selected backend never binds hold 23–67%. That is the Metal side of what #155 did for CUDA.
  Both together would take meshlet at 8,192 vertices from 13.34 to 3.30 MiB per world.
- **Worlds stay isolated.** BVH8 (exact and amortized) returns pair sets identical to
  single-world replays in every sampled world and batching variant, `interleaved` included.
  ST-kNN, meshlet and grid-hash differ from a replay by about as much as two replays differ
  from each other, or two worlds that got the same frames in the same batch (VT 0–0.03%, EE
  0.08–4.3% of pairs). No sampled output has duplicate pairs.
- **Newer meshlet code is faster.** `origin/main` moved after these runs. The same harness on
  `62a63a2`, which adds the Metal meshlet changes from #183 and #147, ran STNC-Meshlet 1.13×
  faster at 256 × 2,048 (38.1k) and 1.21× faster at 256 × 8,192 (15.1k), with 0.1–0.5 MiB less
  per world. An STNC-Hash control moved 1–3% (three rounds,
  [`rounds_62a63a2.csv`](results/m5/rounds_62a63a2.csv)).

### Memory per world

| Vertices | Mode | Topology | RO scratch | State | Unbound | Caller I/O | Sum | Sweep slope | Topology share | Unbound share | Left per world |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | hash | 0.34 | 0.03 | 1.53 | 0.66 | 0.28 | 2.84 | 2.84 | 12% | 23% | 1.84 |
| 2,048 | fast | 0.34 | 0.03 | 1.53 | 0.66 | 0.28 | 2.84 | 2.84 | 12% | 23% | 1.84 |
| 2,048 | meshlet | 0.70 | 0.00 | 0.56 | 2.19 | 0.28 | 3.73 | 3.73 | 19% | 59% | 0.85 |
| 2,048 | bvh | 0.26 | 0.03 | 0.45 | 2.13 | 0.28 | 3.15 | 3.15 | 8% | 67% | 0.77 |
| 2,048 | amort | 0.26 | 0.06 | 0.61 | 2.88 | 1.03 | 4.84 | 4.84 | 5% | 59% | 1.70 |
| 2,048 | grid | 0.20 | 0.38 | 3.03 | 2.03 | 0.28 | 5.91 | 5.92 | 3% | 34% | 3.69 |
| 8,192 | hash | 1.38 | 0.09 | 4.86 | 2.59 | 1.09 | 10.02 | 10.02 | 14% | 26% | 6.05 |
| 8,192 | fast | 1.38 | 0.09 | 4.86 | 2.59 | 1.09 | 10.02 | 10.02 | 14% | 26% | 6.05 |
| 8,192 | meshlet | 2.60 | 0.00 | 2.21 | 7.44 | 1.09 | 13.34 | 13.34 | 19% | 56% | 3.30 |
| 8,192 | bvh | 1.01 | 0.13 | 1.74 | 7.19 | 1.09 | 11.16 | 11.16 | 9% | 64% | 2.96 |
| 8,192 | amort | 1.01 | 0.25 | 2.36 | 10.16 | 4.06 | 17.84 | 17.85 | 6% | 57% | 6.67 |
| 8,192 | grid | 0.75 | 1.48 | 12.28 | 6.81 | 1.09 | 22.42 | 22.43 | 3% | 30% | 14.86 |

Sum = every buffer the engine holds plus the caller's arrays; sweep slope = (peak at 256 worlds, 8 queues − peak at 1 world) / 255 from results.csv. The shares are of Sum: what one shared topology copy would save, the share held in buffers this backend never bound (another backend's workspace and topology, original-order adjacency copies, the engine's standalone I/O buffers), which lazy allocation would save, and what would remain per world with both. RO scratch (overflow lists, queues, indirect arguments, flags) stayed unchanged in this rollout but can be written in others, so it stays per world.

### Cold start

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
bash bench/multi_env/metal/run.sh hash 32 64 8 --preheat-ms 3000 --counters counters.csv --trace trace.csv
python3 bench/multi_env/metal/analyze.py profile counters.csv trace.csv > profile.csv
python3 bench/multi_env/metal/analyze.py results_dir                         # Markdown tables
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
  world on M5 took 2.4–3.1× longer, with 4.0–4.7× longer GPU spans, which is consistent with
  clocks that had not ramped up. `MEV_PREHEAT_MS=0` reproduces #152's protocol;
  [cold start](#cold-start) compares both.
- **Rounds and environment (M5 run).** Points ran in a fresh process each, gated with
  `MEV_GATE_SECS=4` and the default 25% threshold; the gate list also held other local benchmark
  binaries. In rounds 1–3 the desktop kept the GPU about 20% busy before each point
  (`util_before` in `extra.csv`); later rounds started from an idle GPU. A light GPU user from
  another project overlapped the first 40 points of round 1 (2,048 vertices up to 64 worlds) and
  slowed batches of 1 and 4 worlds by up to 3×; the five-round medians at those points skip those
  rows. At 16 and 64 worlds round 1 was 0.69–1.15× the other rounds' median.
- **Encoder timeline.** `--counters` runs one extra rollout after the timed ones with
  stage-boundary timestamps on every encoder. It never feeds the CSV row. That pass ran up to
  1.84× faster than the timed rollouts (see Findings), only partly because of the sampling, so its
  times describe that pass.
- **Sanity checks.** Every step checks the encode status (BVH8 amortized steps skip) and
  rejects empty or over-capacity counters for every timed world.
