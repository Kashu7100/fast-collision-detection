# Independent world resets for CUDA ST-kNN

This experimental extension of [the lockstep benchmark](worlds.md) uses a
device counter for each world. It supports 1 to 65,535 homogeneous worlds
on one GPU with fast budget disabled. It assumes fixed addresses, K=4,
hash stride 2, a fixed query radius, no remapping and no expanded adjacency.
The regular build and single-detector API are unchanged.

## Opt-in library and standalone consumer

On Linux with CUDA, the following build produces a separate library in
`.build/cuda-st-worlds`. This configuration requires the default kernel settings.

```sh
FCD_ST_WORLDS=1 bash scripts/build_cuda.sh
bash bench/multi_env/world_client.sh
```

See [the C declarations](../../cuda/include/fast_collision_st_worlds.h) and
[a shared-library client](world_client.cpp). The client uses the public CUDA
API for detection and the repository's CPU mesh and oracle for validation.
Use one configured ST-kNN prototype.
Provide a host array of disjoint device buffer descriptors, each sized with
`fcd_get_pair_capacity`. Creation copies the descriptors and owns fresh clones.
All clones share the immutable topology. Mutable history, hash tables and
outputs are private to each world. Setup still allocates per world.

```cpp
FcdStWorlds* batch = fcd_cuda_create_st_worlds(prototype, count, rows);
if (!batch) return false;
// After uploading positions and a complete device mask on this stream.
int rc = fcd_cuda_encode_st_worlds(batch, d_reset, stream);
cudaError_t status = cudaStreamSynchronize(stream);
// Consume at most the configured capacity of each local pair list on success.
// The count can exceed that capacity. Check both before using the outputs.
fcd_cuda_destroy_st_worlds(batch);
return rc == 1 && status == cudaSuccess;
```

Keep the device current and serialize calls per batch. During graph capture,
capture the encode call alone. Keep device buffers, mask address and batch
alive until the last replay completes and the graph is released. On an enqueue
or execution error, discard the outputs and re-create the batch after cleanup.
Creation rejects unsupported configurations and conflicting or undersized
declared IO ranges. The caller remains responsible for allocation sizes and
a separate, correctly sized reset mask. The client tests 1, 4, 33 and 1,025
worlds, interleaves eager and replay calls, releases the prototype before
capture and poisons output counts before each step.

## Standalone diagnostics

```sh
python3 -B -m unittest discover -s bench/multi_env -p 'test_*.py'
bash bench/multi_env/worlds.sh results-steps --independent
python3 -B bench/multi_env/analyze_steps.py results-steps
```

## Replay contract

Upload positions and **the complete reset mask** before each launch. Supply one
`uint32_t` per world. A nonzero value on two consecutive steps requests two
resets for that world. Consume the outputs before
submitting the next step. All worlds still execute once per submission.

The captured graph has eight kernels. First, a block per world clears only
marked worlds, including both parities of VT, EE, reverse candidates and hash
counts. The marked worlds begin at local step zero and force a hash refresh.
After motion and packing, a stable partition puts scheduled refresh rows first
inside each tile of at most 1,024 worlds. VT and EE read the same permutation.
Only the lookup order changes. Local step, CFL decisions, hash state and IO
remain attached to the original world. The long-edge pass uses the original
row order. No host read of phase or reset count is required.
The final kernel advances all counters after every EE block has finished.
The same graph instance handles each new mask without recapture.

## Checks

Before launch, a reset-only test fills the resettable storage with sentinels.
It verifies clearing in the first, middle and final worlds and exact preservation
in every other row. The trajectory test runs eleven worlds twice with different
assignments. It covers even and odd phases, consecutive resets, all-world resets,
motion-triggered refreshes, separated inputs and a stretched static trajectory.
The reference uses a separately allocated detector per world, resetting only the
selected detectors. On every step the test checks all counters, hash state,
pair legality and tie-aware CPU recall. A missing sample or additional critical
miss relative to the matched reference fails validation.

The raw files record two baseline cases explicitly. The stretched 2,048-vertex
input has a known cold VT miss. On the 512-vertex input, when the layers come
back into range at local step 103, the direct detector can still return an
empty list. The analyzer checks the exact CPU counts for this input and rejects
any additional empty/nonempty discrepancy. Counts alone cannot prove pair
identity or absence of penetration.

## Timing

The 2,048-vertex timing runs use 64 or 1,024 worlds. Each mode gets one discarded
rollout and four measured rollouts of six warmup and 24 measured steps.
`lock` uses the original host phase. `device` and `replay` use the independent
scheduler with no timed resets. `device_reset` and `replay_reset` reset a
rotating 1/16 of worlds per timed step. Only the last two do equivalent reset work.
The full mask and inputs are in place before timing. Wall time includes device
reset work, detection and stream synchronization. Submission time is for the
whole batch. Neither includes CPU uploads, graph construction or a physics solver.

## Isolate scheduling cost

```sh
bash bench/multi_env/worlds.sh results-sweep --sweep
```

The sweep compares the same captured graph with the partition enabled and
disabled. The control initializes an identity index table. It keeps the index
loads in both kernels. Compare each scene and reset pattern within a row of
`sweep.csv`. A positive `saved_pct` means less time with grouping. Times are
medians of four rollout means in microseconds per world-step. The percentages
are computed from paired rollout means, with observed minimum and maximum.
The two scenes are double-layer shear (2,048 vertices) and single-layer folding
(1,936 vertices). Pattern zero has no timed resets. Positive 16 and 4 rotate
a fixed fraction of worlds. Negative values draw the same fraction without
replacement independently per step, with shared seeds across both arms.
All input trajectories advance even when detection history is reset. The
benchmark checks final counters and permutations, and compares critical
miss counts for three sampled worlds at the end of each pair. The separate
trajectory audit above covers all worlds on every audited step.
