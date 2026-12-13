# Independent world resets for CUDA ST-kNN

This experimental extension of [the lockstep benchmark](worlds.md) uses a
device counter for each world. It assumes fixed addresses and topology, K=4,
hash stride 2, a fixed query radius, no remapping and no expanded adjacency.
The regular detector API is unchanged.

```sh
python3 -B -m unittest discover -s bench/multi_env -p 'test_*.py'
bash bench/multi_env/worlds.sh results-steps --independent
python3 -B bench/multi_env/analyze_steps.py results-steps
```

## Replay contract

Upload positions and **the complete reset mask** before each launch. A set bit
on two consecutive steps requests two resets. Consume the outputs before
submitting the next step. All worlds still execute once per submission.

The captured graph has seven kernels. First, a block per world clears only
marked worlds, including both parities of VT, EE, reverse candidates and hash
counts. The marked worlds begin at local step zero and force a hash refresh.
Motion, packing, VT, the long-edge queue and EE then use the local phase.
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
