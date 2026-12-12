# Independent Metal environments

Metal counterpart of the [CUDA multi-environment baseline](../README.md) for
[#151](https://github.com/LuckyIYI/fast-collision-detection/issues/151). It runs the same
lockstep batch on Apple GPUs: one `FastCollisionEngine` per world, each with a copy of the
same rest topology and its own temporal state, positions, counters and output arrays.
Worlds are never merged into one mesh, so no world can see another world's primitives.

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
  World *i* starts at step *i* modulo 8. Mean VT/EE counts match the CUDA CSV.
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
- **Pre-heat (departure from #152).** The default sweep runs untimed batches for 3 s in each
  process before the five rollouts (`MEV_PREHEAT_MS`, `--preheat-ms`). Apple GPUs raise their
  clocks only under sustained load, so without it small batches are timed at low clocks.
  `MEV_PREHEAT_MS=0` reproduces #152's protocol; [cold start](#cold-start) compares both.
- **Sanity checks.** Every step checks the encode status (BVH8 amortized steps skip) and
  rejects empty or over-capacity counters for every timed world.
