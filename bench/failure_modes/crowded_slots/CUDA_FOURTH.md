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

The CUDA experiment has been exercised on Windows with an RTX 3080 Ti Laptop. Linux commands are provided for replication. Run the Python scripts as separate processes. The existing Metal scene harness has its own library discovery override.

## What changes

At every scheduled search, inspect the contiguous rows of CUDA Hash at stride 2. A vertex–triangle pair is exterior if the two features belong to different connected components, or their rest distance is at least the 7.5 mm search radius. For a full row with no exterior face, look for the nearest exterior face strictly within the current radius. Apply the ordinary shared-vertex and one-ring exclusions with the crease exception. Break distance ties by face ID. If successful, replace entry four in the solver input. Leave all other entries, edge–edge output, detector history, counts and search cadence alone.

The helper orders rest centroids once by recursive spatial splits. It refits boxes for groups of eight and 256 triangles at every search. A previously selected face can tighten the distance bound after revalidation. The search still visits all boxes that can improve the result. Use one helper per fixed mesh, radius, device and stream. The contiguous row assumption is specific to the CUDA Hash K=4 emit path.

## How to read the results

- The run prints one JSON object per trial. The default is the 7° drop, 2.6 mm spacing, 3 m/s, three frames and 60 searches. Use `--turn 19`, `--turn 37` or `--h 0.0029` for the other settings. Repeats alternate arm order. Frame indices start at zero.
- `--verify` compares all emitted VT targets with an exhaustive scan on the same search input. It checks equivalence to this exterior rule. It does not certify nearest-four recall. `--sweeps` also runs the existing slower CPU sign-change checks between searches. These can miss tangencies or multiple roots with matching endpoint signs.
- Time on an otherwise idle GPU. The timing script generates one trajectory, then compares both detector paths on exactly those 60 positions. It reports CUDA event microseconds per search and all raw samples across eight blocks. Each sample is one warmed graph replay. The first pose follows the last pose on replay. Allocation, setup, transfer, solver and verification costs are excluded.
- The benchmark leaves all runtime defaults intact. One drop family cannot establish garment safety. On the 7° case, expect conventional critical nearest-four VT recall to fall substantially when contacts are reassigned.
