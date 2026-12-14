# FastCollision Leaderboard — Suite v3 (13 Scenarios)

All official tables are **1 table per backend**, **3 methods × 3 tiers = 9 rows each**, **maintainer-verified apples-to-apples on reference hardware** (**Apple M5** for Metal; the **exact same NVIDIA Tesla T4** for CUDA and Warp) against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **13 dynamic temporal trajectories (Suite v3)** (`Invalid == 0` required on all 13 scenes, including S13 `8K Approaching Impact` enforcing the `≤ 0.5r` no-tunneling CFL bound).

---

## Recall-Target Tiers (Pareto Frontier)

Tiers are defined by **recall target, not by algorithm name**. Any method with tunable speed/recall configs (e.g., stride, probe budget, candidate cap) is rated across **all 3 tiers** without regressing its faster tier:

- **Tier 1 — Exact (`100.0%` VT & EE crit):** Zero misses.
- **Tier 2 — High-Recall (`≥ 99.5%` VT & EE crit):** Near-exact temporal collision detection.
- **Tier 3 — Fast (`≥ 95.0%` VT & EE crit):** Maximum GPU speed where ~1–5% lower recall is tolerable in closed-loop simulation.

> **Speed vs. Recall Policy:** Always-on recall improvements to an existing tier should stay within `≤ 1–5%` runtime cost. Larger speed sacrifices for marginal recall must preserve the faster config or expose a tunable budget so the method is rated in each tier independently.

---

## 1. Metal (`Apple M5`, `bash scripts/score.sh` — Suite v3, 13 scenes)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **5.547 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.444 ms** | 100.0% | 98.3% | 98.9% | 97.9% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **4.154 ms** | 99.9% | 99.9% | 99.7% | 99.6% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | `fast, s=6` | **3.105 ms** | 98.5% | 99.1% | 97.7% | 97.5% | PASS |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | `s=6, high` | **3.564 ms** | 99.9% | 99.6% | 99.7% | 99.0% | PASS |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **3.250 ms** | 99.9% | 99.5% | 99.7% | 98.4% | PASS |

*(Also tracked in `score.sh`: `st-knn (hash s=1)` Tier 2 = `4.645 ms`, `100.0% VT / 99.9% EE` Crit, `99.9% / 99.7%` Top-4.)*

---

## 2. CUDA (`NVIDIA Tesla T4`, `bash scripts/score_cuda.sh --device-only` — Suite v3, 13 scenes)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **5.712 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.001 ms** | 100.0% | 98.3% | 98.9% | 97.9% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **4.579 ms** | 99.9% | 99.9% | 99.8% | 99.6% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | `fast, s=6` | **3.041 ms** | 98.6% | 99.1% | 97.9% | 97.6% | PASS |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | `s=6, high` | **3.619 ms** | 99.9% | 99.8% | 99.7% | 99.1% | PASS |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **3.083 ms** | 99.9% | 99.6% | 99.7% | 98.5% | PASS |

*(Also tracked in `score_cuda.sh`: `st-knn (hash s=1)` Tier 2 = `5.445 ms`, `100.0% VT / 99.9% EE` Crit, `99.9% / 99.7%` Top-4.)*

Contributor measurements on [NVIDIA A100](docs/results/suite-v3-a100.md) cover all eight CUDA configurations and the Newton / Warp capacity sweep on the same GPU.

---

## 3. Warp (`NVIDIA Tesla T4`, `bash scripts/score_warp.sh` — Suite v3, 13 scenes, same T4 as CUDA)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `warp-fast` | **7.128 ms** | 99.9% | 99.6% | 99.8% | 99.0% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **5.163 ms** | 99.4% | 98.9% | 98.9% | 94.8% | PASS |

*(Also tracked in `bench_warp.py`: default `warp` Tier 2 with step-4 expansion = `7.985 ms`, `99.9% VT / 99.7% EE` Crit, `99.8% / 99.1%` Top-4. For contributor-reported NVIDIA L40 Warp numbers at PR #56 — `0.651 ms` — see [docs/warp.md](docs/warp.md).)*

---

## Reference Baselines (Not Hillclimb Targets)

| Baseline | Hardware / Suite | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `grid-hash (exact)` (Metal) | Apple M5 / Suite v3 (13) | **17.186 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.30x | PASS |
| `grid-hash (exact)` (CUDA) | Tesla T4 / Suite v3 (13) | **15.302 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.30x | PASS |
| `Metal Hardware RT` (`baselines/metal_rt/`, `4` slots) | Apple M5 / Suite v3 (13) | **53.161 ms** | 97.9% | 97.9% | 80.5% | 78.6% | 3620x (0.41x) | FAIL (bloat) |
| `BVTT Front Tracking` (`baselines/bvtt_front/`, default caps) | Apple M5 / Suite v3 (13) | **30.669 ms** | 85.1% | 73.9–74.4% | 84.5% | 74.2–74.3% | 135–144x (2.64x) | FAIL (10/13 overflow) |
| `BVTT Front Tracking` (`baselines/bvtt_front/ --overflow-free`) | Apple M5 / Suite v3 (13) | **82.177 ms** | 99.98% | 100.0% | 99.99% | 100.0% | 5397x (3.40x) | FAIL (bloat) |
| `GIPC Morton LBVH` (`baselines/gipc_lbvh/`, overflow-free) | Tesla T4 / Suite v3 (13) | **401.5 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 3622x | FAIL (bloat) |
| `Newton / Warp` (default `16/32` slots, PR #68*) | Separate GPU / Suite v3 (12) | **33.781 ms*** | 68.8% | 87.9% | 72.0% | 90.5% | 3923x | FAIL |
| `Newton / Warp` (overflow-free `201/351` slots*) | Separate GPU / Suite v3 (12) | **34.832 ms*** | 100.0% | 100.0% | 100.0% | 99.8% | 3923x | REF |

*\*`Newton / Warp` (PR #68) ran `~18×` slower than `st-knn s=2` on that GPU; default `16/32` slots silently drop 95M VT / 435M EE entries. Full 13-scene Suite v3 A100 and Apple M5 external baseline measurements (matched `s >= 5` warm-up window, `fcd-bench --score-pairs`) are in **[docs/results/suite-v3-a100.md](docs/results/suite-v3-a100.md)** and **[docs/results/suite-v3-m5-baselines.md](docs/results/suite-v3-m5-baselines.md)**.*

---

## See Also
- **[README.md](README.md)** — quickstart, APIs, and open challenges
- **[AUTHORS.md](AUTHORS.md)** — all 32 paper co-authors & PR credits
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — 3-tier rules & submission checklist
