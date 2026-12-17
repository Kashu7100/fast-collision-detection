# An exterior fourth vertex–triangle contact on CUDA

This is an opt-in experiment for [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160#issuecomment-7755146358). It tests Frank-ZY-Dou's proposal to reserve one existing entry for a face outside the rest neighborhood. Use the two-sheet drop from [#255](https://github.com/LuckyIYI/fast-collision-detection/pull/255) and the existing Newton VBD solver. The experiment trades nearest-four recall for a chance to keep the two sheets apart.

## Run

Start at the repository root with Python 3.11, NumPy, Newton 1.8.0, Warp 1.20.0 and a **K=4** CUDA build. Build the extra benchmark library separately. Adjust the architecture for your GPU. The Windows example uses an x64 Visual Studio developer prompt with NVCC on PATH.

```powershell
.\scripts\build_cuda.ps1
$dir = "bench/failure_modes/crowded_slots"
$lib = ".build/cuda/fourth.dll"
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_86 --cudart shared -allow-unsupported-compiler -Xcompiler /O2,/MD,/EHsc -DFCD_ST_KNN_SLOTS=4 -DFCD_BVH_TOP_K=4 -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src -shared "$dir/cuda_fourth.cu" -o $lib
python "$dir/check_fourth.py" $lib
python "$dir/cuda_fourth.py" $lib --verify --sweeps --repeats 3
python "$dir/time_fourth.py" $lib --source stock
python "$dir/time_fourth.py" $lib --source fourth
```

On Linux the corresponding build is

```sh
bash scripts/build_cuda.sh
dir=bench/failure_modes/crowded_slots
lib=.build/cuda/fourth.so
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_86 -Xcompiler -fPIC -DFCD_ST_KNN_SLOTS=4 -DFCD_BVH_TOP_K=4 -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src -shared "$dir/cuda_fourth.cu" -o "$lib"
python "$dir/check_fourth.py" "$lib"
python "$dir/cuda_fourth.py" "$lib" --verify --sweeps --repeats 3
```

Run the Python scripts as separate processes. The existing Metal scene harness has its own library discovery override. The CPU diagnostics can be tested without a detector build using `python bench/failure_modes/crowded_slots/test_fourth_metrics.py` with NumPy.

The default comparison is stock Hash versus the fourth-slot helper. Add `--boundary` to either runner to compare the original helper with boundary recovery. Rebuild the benchmark library before using the new option.

```sh
python "$dir/cuda_fourth.py" "$lib" --boundary --verify --sweeps --repeats 3
python "$dir/time_fourth.py" "$lib" --boundary --source fourth
```

## What changes

At every scheduled search, inspect the contiguous rows of CUDA Hash at stride 2. A vertex–triangle pair is exterior if the two features belong to different connected components, or their rest distance is at least the 7.5 mm search radius. For a full row with no exterior face, look for the nearest exterior face strictly within the current radius. Apply the ordinary shared-vertex and one-ring exclusions with the crease exception. Break distance ties by face ID. If successful, replace entry four in the solver input. Leave all other entries, edge–edge output, detector history, counts and search cadence alone.

With `--boundary`, a full row with **exactly one** exterior face also qualifies if the owner touches an edge used by just one triangle. Search for a face more than 10 nm closer and replace the existing exterior entry in place, even if it is first. This preserves all three local entries. Partial rows and rows with multiple exterior faces stay unchanged. The helper stores one additional int32 flag per vertex.

The helper orders rest centroids once by recursive spatial splits. It refits boxes for groups of eight and 256 triangles at every search. A previously selected face can tighten the distance bound after revalidation. The search still visits all boxes that can improve the result. Use one helper per fixed mesh, radius, device and stream. The contiguous row assumption is specific to the CUDA Hash K=4 emit path.

## How to read the results

- The run prints one JSON object per trial. The default is the 7° drop, 2.6 mm spacing, 3 m/s, three frames and 60 searches. Use `--turn 19`, `--turn 37` or `--h 0.0029` for the other settings. Repeats alternate arm order. Frame indices start at zero.
- `--verify` compares all emitted VT targets with an exhaustive scan on the same search input. It checks equivalence to this exterior rule. It does not certify nearest-four recall.
- With `--sweeps`, `swept_vt` and `swept_ee` retain the totals over the 59 intervals between the 60 queries. `final_swept_vt` and `final_swept_ee` cover the last query to the final solver state separately. Check all four counts alongside the frame-end intersections. A surface can pass through another and end clear. Sign changes can still miss tangencies or multiple roots with matching endpoint signs.
- Time on an otherwise idle GPU. The timing script generates one trajectory, then compares both detector paths on exactly those 60 positions. It reports CUDA event microseconds per search and all raw samples across eight blocks. Each sample is one warmed graph replay. The first pose follows the last pose on replay. Allocation, setup, transfer, solver and verification costs are excluded.
- The benchmark leaves all runtime defaults intact. One drop family cannot establish garment safety. On the 7° case, expect conventional critical nearest-four VT recall to fall substantially when contacts are reassigned.

### Exterior coverage

Each trial reports `exterior` for one zero-based query (`--coverage-search 6` by default). An independent float64 CPU calculation applies the same eligibility rules to the saved positions. Each eligible vertex counts once, even if the detector returned no row for it.

| Field | Count |
|---|---|
| `eligible_vertices` | Vertices with an eligible exterior face strictly within half the query radius (3.75 mm). |
| `any_exterior` | Those vertices with at least one eligible exterior face returned within the full radius (7.5 mm). |
| `nearest_exterior` | Those vertices with a returned exterior face within 10 nm of the nearest eligible exterior distance. Tied face IDs receive equal credit. |

Both helpers report `before_edit` on the same input. The original fourth-slot rule skips a row that already has an exterior face, even when a closer one exists. This is why full coverage can coexist with missed nearest faces. These diagnostics run outside the timing script.

In six paired 7° drops on Windows (RTX 3080 Ti Laptop, `--verify`, one pair with `--sweeps`), the edit raised coverage at search 6 from 181–205 to 1,760 of 1,760 vertices. Nearest coverage rose from 145–162 to 1,716–1,725. All six stock trials had frame-end crossings. One fourth-slot trial had six crossings at each frame end despite covering all 1,760 vertices at search 6. The swept pair had zero events in the final interval for both methods.

### Boundary recovery on the 7° drop

In two new failures, opposing boundary vertices had farther exterior faces in slot one. At search 6, vertices 10 and 904 in one trial and 11 and 905 in the other missed their nearest exterior faces. Replaying each saved prefix three times gave six failures. Repairing either vertex alone cleared all 12 single-contact replays. Repairing only the other critical misses still failed 6/6. EE lists and positions matched through search 6.

| K=4 helper | Trials with crossings | Nearest exterior coverage | Critical Top-4 VT recall |
|---|---:|---:|---:|
| Original fourth slot | 2/200 | 97.58% | 75.46% |
| Boundary recovery | 0/200 | 99.04% | 75.77% |

The crossing counts are descriptive. The two three-frame series used an RTX 3080 Ti Laptop and had no solver drops. The exhaustive checks passed on all 24,000 searches. Both series used the experimental build. This build reproduced both failures and cleared both with `--boundary`. Its output matched the experiment on 377 drop searches and 16 sleeve poses.

Coverage and recall compare the same 200 saved search-6 inputs, with 1,760 eligible vertices each. Stock Hash scored 91.15% Top-4 VT recall. Boundary recovery changed no contacts on the sleeve replay.

Against the original helper, median paired detector time changed by less than 0.2% on each of three drop traces and by −0.36% on the sleeve. These are CUDA event timings from eight interleaved blocks of 16 warmed graph replays per method on fixed inputs. Treat them as roughly equal on this GPU. Solver time is excluded.
