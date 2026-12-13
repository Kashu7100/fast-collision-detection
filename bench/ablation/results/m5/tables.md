# STNC-Hash (`st-knn`) Unified Operator & Execution-Model Ablation (`Apple M5`)

- **Device**: `Apple M5`
- **Suite**: Suite v3 (`13` dynamic trajectories, frozen CPU spatial-hash oracle, 3-substep temporal window, `K = 4`)
- **Protocol**: `7` interleaved single-encoder rounds for operator ablations (per-scene median GPU ms summed across 13 scenes); `6` interleaved `MTLCounterSampleBuffer` stage-timestamp rounds for per-kernel & execution-model breakdown.

## 1. Unified Operator Ablation (`st-knn`, `hash s=2`)

| Variant | Sum GPU ms | Δ Time | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Worst Scene (min Crit) | Invalid |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Full STNC-Hash (hash s=2) | **4.580 ms** | baseline | 99.93% | 99.89% | 99.75% | 99.56% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Self-temporal reuse (T_{t-1}) | **4.614 ms** | +0.7% | 97.93% | 99.51% | 98.11% | 99.07% | 32K Single-Layer Fold (83.9%) | 0 |
| w/o All temporal state (memoryless s=2) | **2.790 ms** | -39.1% | 89.21% | 86.22% | 86.05% | 83.03% | 8K Two-Layer Shear (63.1%) | 0 |
| w/o Graph-JFA (N_Q) | **3.975 ms** | -13.2% | 99.88% | 99.73% | 99.57% | 98.84% | 8K Tight Twist (98.8%) | 0 |
| w/o Reverse hints (R_{t-1}) | **3.940 ms** | -14.0% | 99.82% | 98.78% | 99.49% | 98.63% | 10K Unstructured Fold (94.0%) | 0 |
| w/o VT-derived EE seeding | **3.585 ms** | -21.7% | 99.93% | 97.23% | 99.75% | 96.40% | 8K Fast Flick (86.0%) | 0 |
| w/o Target frontier (VT=0, EE=0) | **3.795 ms** | -17.1% | 96.68% | 99.34% | 96.01% | 98.30% | 32K Two-Layer Shear (83.2%) | 0 |
| EE Wing Frontier: 0 expansions | **4.111 ms** | -10.2% | 99.92% | 99.53% | 99.74% | 98.61% | Coarse-on-Fine Contact (97.7%) | 0 |
| EE Wing Frontier: 1 expansion | **4.286 ms** | -6.4% | 99.93% | 99.64% | 99.75% | 98.90% | Coarse-on-Fine Contact (98.4%) | 0 |
| EE Wing Frontier: 2 expansions | **4.422 ms** | -3.4% | 99.92% | 99.77% | 99.74% | 99.21% | Coarse-on-Fine Contact (99.0%) | 0 |
| EE Wing Frontier: 4 expansions (K) | **4.679 ms** | +2.2% | 99.92% | 99.90% | 99.74% | 99.58% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o CFL motion gate | **4.409 ms** | -3.7% | 98.00% | 97.94% | 97.84% | 97.62% | 8K Fast Flick (75.0%) | 0 |
| w/o Reservoir overflow | **4.504 ms** | -1.6% | 99.68% | 99.88% | 99.59% | 99.54% | 32K Single-Layer Fold (96.8%) | 0 |
| w/o Surface-column wide-face filing | **4.512 ms** | -1.5% | 99.92% | 99.89% | 99.74% | 99.56% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Crowded-bucket wide scan | **4.535 ms** | -1.0% | 99.92% | 99.89% | 99.74% | 99.53% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Morton mesh remap | **4.660 ms** | +1.8% | 99.93% | 99.89% | 99.75% | 99.54% | 12K Irregular Sleeve (99.4%) | 0 |
| Tier-3 fast budget (fast, s=6) | **3.672 ms** | -19.8% | 99.90% | 99.75% | 99.57% | 98.94% | 12K Irregular Sleeve (99.0%) | 0 |

## 2. Per-Kernel GPU Stage Breakdown (`st-knn`, `hash s=2`)

| Stage Kernel | 13-Scene Sum (best-half ms) | 13-Scene Sum (median ms) | Share |
|---|---:|---:|---:|
| `st_cfl_check` | 0.025 ms | 0.025 ms | 0.5% |
| `st_pack_insert_hash` | 0.254 ms | 0.258 ms | 5.6% |
| `st_prop_vt` | 1.434 ms | 1.442 ms | 31.8% |
| `st_prop_ee_long` | 0.230 ms | 0.231 ms | 5.1% |
| `st_prop_ee` | 2.573 ms | 2.583 ms | 57.0% |
| **Total (5 sampled passes)** | **4.516 ms** | **4.539 ms** | **100.0%** |

## 3. Metal Execution-Model & Register-Layout Comparison (`hash s=2`)

| Execution / Memory Variant | `st_prop_vt` (ms) | Δ VT | `st_prop_ee` (ms) | Δ EE | 5-Pass Total (ms) | Δ Total | VT / EE Crit | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-thread/query + hoisted 1-ring (Metal default) | 1.434 | — | 2.573 | — | **4.516** | baseline | 99.93% / 99.89% | 0 |
| 4-lane cooperative VT (per-cell quad) | 1.354 | -5.6% | 2.564 | -0.3% | **4.431** | -1.9% | 99.92% / 99.89% | 0 |
| 4-lane cooperative VT (2x2 flattened hash-layer) | 1.382 | -3.6% | 2.559 | -0.5% | **4.453** | -1.4% | 99.92% / 99.89% | 0 |
| 1-thread/query + on-demand 1-ring (0 live regs) | 1.616 | +12.7% | 3.261 | +26.8% | **5.408** | +19.8% | 99.92% / 99.89% | 0 |

## 4. 4-Lane VT Candidate Distance Active-Lane Distribution

| Candidate Source | Quad Calls | 0 Lanes | 1 Lane | 2 Lanes | 3 Lanes | 4 Lanes | Mean Active Lanes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal (`own`) | 3425373 | 12.50% | 0.55% | 2.34% | 4.62% | 79.99% | **3.391** |
| Reverse hints (`rev`) | 2979132 | 53.26% | 34.58% | 10.33% | 1.72% | 0.10% | **0.608** |
| Graph-JFA (`vertGraph8`) | 8447591 | 46.99% | 28.13% | 17.10% | 6.60% | 1.18% | **0.868** |
| Spatial hash (`2x2x2`) | 16455479 | 56.01% | 28.00% | 11.35% | 3.78% | 0.87% | **0.655** |
| Face frontier (`faceAdj4`) | 11854450 | 33.49% | 36.93% | 21.89% | 7.57% | 0.13% | **1.039** |
| **All phases** | **43162025** | **44.41%** | **28.75%** | **14.58%** | **5.30%** | **6.95%** | **1.016** |
