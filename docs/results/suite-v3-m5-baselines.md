# Suite v3 External Baselines on Apple M5

Measured for [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114) using the [#94 interchange harness](https://github.com/LuckyIYI/fast-collision-detection/pull/94) with matched five-step warm-up exclusion (`s >= 5`).

**Hardware** — Apple M5 (10-core GPU, 32 GB unified memory, Metal 4), macOS 26.7.3 (Build 25G342), AC power (zero thermal or performance throttling warnings), Swift 6.3.3 (`-c release` / `swiftc -O`).

All eight built-in detectors (`fcd-bench`) and the three Apple Metal external baseline configurations (`baselines/metal_rt`, `baselines/bvtt_front` with default caps, and `baselines/bvtt_front --overflow-free`) were measured sequentially on the same idle Apple M5. One full warm-up repeat per configuration was discarded. Timings report the median `[min–max]` across three undisturbed measured repeats (without `--pairs-out` readback blits); within each repeat, every scene takes the median of three GPU passes averaging substeps `s >= 5` (25 timed substeps out of 30, matching `Sources/fcd-bench/main.swift`). Quality, bloat, and invalid-pair counts come from separate `--pairs-out` streams graded by the frozen CPU spatial-hash oracle (`fcd-bench --score-pairs`).

```bash
swift build -c release --product fcd-bench
bash baselines/metal_rt/run_metal_rt.sh --json /tmp/metal_rt.json
bash baselines/metal_rt/run_metal_rt.sh --pairs-out /tmp/metal_rt.pr
.build/release/fcd-bench --score-pairs /tmp/metal_rt.pr --label "Metal Hardware RT"
bash baselines/bvtt_front/run_bvtt_front.sh --json /tmp/bvtt_default.json
bash baselines/bvtt_front/run_bvtt_front.sh --overflow-free --json /tmp/bvtt_overflow_free.json
bash baselines/bvtt_front/run_bvtt_front.sh --overflow-free --pairs-out /tmp/bvtt_of.pr
.build/release/fcd-bench --score-pairs /tmp/bvtt_of.pr --label "BVTT Front (overflow-free)"
```

## Overall

| Detector / baseline | Tier | Config | Sum GPU ms | VT crit | EE crit | VT Top-4 | EE Top-4 | Avg bloat (ex-FF) | Overflow | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `bvh8` | Tier 1 | `exact, s=1` | 7.5750 [5.8256–9.3871] | 100.0000% | 99.9995% | 100.0000% | 99.9998% | 0.3045× (0.3226×) | — | PASS |
| `bvh8` | Tier 3 | `amort, s=2` | 5.9577 [5.9468–6.2920] | 99.9660% | 98.3081% | 98.8990% | 97.8577% | 0.5224× (0.5434×) | — | PASS |
| `st-knn` | Tier 2 | `hash s=2` | 6.1934 [4.9324–6.8964] | 99.9230–99.9268% | 99.8850–99.8902% | 99.7449–99.7496% | 99.5576–99.5594% | 0.3040× (0.3220×) | — | PASS |
| `st-knn` | Tier 3 | `fast, s=6` | 5.9757 [4.9510–6.0737] | 99.9002–99.9028% | 99.7505–99.7542% | 99.5719–99.5771% | 98.9420–98.9441% | 0.3033× (0.3214×) | — | PASS |
| `st-knn` | Tier 2 | `hash s=1` | 8.2879 [5.7055–8.8696] | 99.9733–99.9741% | 99.9025–99.9047% | 99.8707–99.8717% | 99.6639–99.6651% | 0.3042× (0.3222×) | — | PASS |
| `meshlet-knn` | Tier 3 | `s=6` | 2.3094 [2.2908–3.0506] | 99.8774% | 99.4683–99.4690% | 99.6731% | 98.4190–98.4197% | 0.3031× (0.3211×) | — | PASS |
| `meshlet-knn` | Tier 2 | `s=6, high` | 3.6183 [3.2455–3.9029] | 99.8774% | 99.6786–99.6793% | 99.6731% | 99.0948–99.0962% | 0.3037× (0.3217×) | — | PASS |
| `grid-hash` | Reference | `exact` | 18.1951 [17.6166–19.8329] | 100.0000% | 99.9995% | 100.0000% | 99.9998% | 0.3045× (0.3226×) | — | PASS |
| `Metal Hardware RT` | Reference | `4 slots` | 53.1610 [52.8787–54.2200] | 97.9312% | 97.9214% | 80.5425% | 78.6024% | 3620.48× (0.41×) | — | FAIL (bloat) |
| `BVTT Front Tracking` | Reference | `default caps` | 30.6694 [30.5819–31.1545] | 85.1179–85.1298% | 73.9150–74.3832% | 84.5189–84.5363% | 74.1799–74.3394% | 134.81–144.37× (2.64×) | 10 / 13 | FAIL |
| `BVTT Front Tracking` | Reference | `overflow-free` | 82.1775 [82.0447–82.2377] | 99.9806% | 100.0000% | 99.9858% | 100.0000% | 5397.22× (3.40×) | 0 / 13 | FAIL (bloat) |

`Invalid == 0` across every scene, configuration, and repeat. On the same Apple M5 session (`st-knn (hash s=2)` = `6.193 ms`, `meshlet-knn (s=6, high)` = `3.618 ms`, `bvh8 (exact, s=1)` = `7.575 ms`), `Metal Hardware RT` (`53.161 ms`) runs `8.6×` slower than `st-knn (hash s=2)` (`12.8×` against the `4.154 ms` M5 scoreboard run) and `14.7×` slower than `meshlet-knn (s=6, high)`. Overflow-free `BVTT Front Tracking` (`82.177 ms`) runs `13.3×` slower than paired `st-knn (hash s=2)` (`19.8×` vs. scoreboard), `22.7×` slower than `meshlet-knn (s=6, high)`, and `10.8×` slower than paired `bvh8 (exact, s=1)`.

### Effect of the five-step warm-up exclusion

| Baseline | Matched window (`s >= 5`, 25 steps) | Legacy window (`--include-warmup`, 30 steps) | Refit ms (`s >= 5`) | Query / Front+Query ms (`s >= 5`) |
| --- | ---: | ---: | ---: | ---: |
| `Metal Hardware RT` (`4 slots`) | 53.161 ms | 53.142 ms | 1.543 ms | 51.626 ms |
| `BVTT Front Tracking` (`default caps`) | 30.669 ms | 82.057 ms | 1.769 ms | 28.895 ms |
| `BVTT Front Tracking` (`--overflow-free`) | 82.177 ms | 127.404 ms | 1.749 ms | 80.443 ms |

`Metal Hardware RT` is stateless per substep, so skipping the first five substeps changes its 13-scene sum by less than `0.04%` (`53.161 ms` vs. `53.142 ms`). By contrast, `BVTT Front Tracking` seeds 528 depth-5 node pairs at `s = 0` and expands the binary BVH hierarchy down to millions of leaf pairs on cold start: under default caps, the front hits its `2M`-entry ceiling during warm-up and thereafter processes a truncated front in `30.669 ms` (`s >= 5`, dropping entries on 10 of 13 scenes), whereas `--overflow-free` retains the full `109.2M`-entry peak front on `8K Fast Flick` (`6.14 GB` of front/pair buffers) and takes `82.177 ms` (`s >= 5`).

## Per-scene external baseline results

| Scene | Baseline / caps | GPU ms/step | Refit ms | Query/Front ms | VT crit | EE crit | VT Top-4 | EE Top-4 | Bloat | Cap scale (buffers) | Peak front (F / E) | Peak pairs (VT / EE) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 8K Two-Layer Shear | `metal-rt, 4 slots` | 1.009 [0.997–1.013] | 0.108 | 0.893 | 100.00% | 100.00% | 96.49% | 96.64% | 0.54× | 4/query | — | 27146 / 63632 |
| 8K Two-Layer Shear | `bvtt, default` | 1.749 [1.747–1.755] | 0.091 | 1.657 | 96.14–96.67% | 59.88–61.62% | 95.41–95.42% | 58.97–59.84% | 1.98–1.99× | 1× (0.10 GB) (overflow) | 2497122 / 2786913 | 428538 / 225455 |
| 8K Two-Layer Shear | `bvtt, overflow-free` | 2.624 [2.621–2.624] | 0.090 | 2.533 | 100.00% | 100.00% | 100.00% | 100.00% | 2.87× | 8× (0.77 GB) | 3646233 / 7412835 | 428538 / 225455 |
| 8K Folding Impact | `metal-rt, 4 slots` | 0.763 [0.763–0.782] | 0.103 | 0.661 | 100.00% | 100.00% | 99.73% | 100.00% | 0.55× | 4/query | — | 32752 / 71568 |
| 8K Folding Impact | `bvtt, default` | 0.529 [0.527–0.559] | 0.089 | 0.440 | 100.00% | 100.00% | 100.00% | 100.00% | 2.80× | 1× (0.10 GB) | 385468 / 541888 | 345147 / 186004 |
| 8K Folding Impact | `bvtt, overflow-free` | 0.523 [0.522–0.525] | 0.084 | 0.438 | 100.00% | 100.00% | 100.00% | 100.00% | 2.80× | 8× (0.77 GB) | 385468 / 541888 | 345147 / 186004 |
| 8K Single-Layer Fold | `metal-rt, 4 slots` | 2.231 [2.227–2.240] | 0.113 | 2.117 | 100.00% | 100.00% | 82.61% | 79.18% | 0.45× | 4/query | — | 32399 / 95603 |
| 8K Single-Layer Fold | `bvtt, default` | 1.533 [1.529–1.669] | 0.097 | 1.439 | 100.00% | 100.00% | 100.00% | 99.97% | 4.60× | 1× (0.10 GB) (overflow) | 1270136 / 2059966 | 864683 / 507399 |
| 8K Single-Layer Fold | `bvtt, overflow-free` | 1.520 [1.519–1.525] | 0.091 | 1.428 | 100.00% | 100.00% | 100.00% | 100.00% | 4.63× | 8× (0.77 GB) | 1270136 / 2085116 | 864683 / 507399 |
| 8K Rotated Crossing | `metal-rt, 4 slots` | 1.582 [1.581–1.587] | 0.122 | 1.460 | 100.00% | 99.99% | 98.30% | 98.40% | 0.62× | 4/query | — | 27020 / 63578 |
| 8K Rotated Crossing | `bvtt, default` | 1.518 [1.507–1.522] | 0.093 | 1.425 | 100.00% | 92.13–92.25% | 100.00% | 93.39–93.50% | 2.69× | 1× (0.10 GB) (overflow) | 1935393 / 2132144 | 397088 / 209574 |
| 8K Rotated Crossing | `bvtt, overflow-free` | 1.667 [1.665–1.680] | 0.091 | 1.576 | 100.00% | 100.00% | 100.00% | 100.00% | 2.94× | 8× (0.77 GB) | 1935393 / 3816454 | 397088 / 209574 |
| 32K Two-Layer Shear | `metal-rt, 4 slots` | 9.857 [9.635–10.500] | 0.221 | 9.636 | 94.99% | 93.16% | 39.89% | 19.95% | 0.21× | 4/query | — | 131072 / 388588 |
| 32K Two-Layer Shear | `bvtt, default` | 6.421 [6.418–6.670] | 0.337 | 6.085 | 53.98–54.10% | 32.75–33.12% | 42.27–42.31% | 17.72–17.83% | 0.86× | 1× (0.23 GB) (overflow) | 6690492 / 6785161 | 7048908 / 3590727 |
| 32K Two-Layer Shear | `bvtt, overflow-free` | 18.373 [18.366–18.380] | 0.354 | 18.027 | 100.00% | 100.00% | 100.00% | 100.00% | 3.84× | 8× (1.86 GB) | 26527953 / 40316474 | 7186692 / 3636217 |
| 32K Single-Layer Fold | `metal-rt, 4 slots` | 18.916 [18.744–19.106] | 0.218 | 18.697 | 92.47% | 93.10% | 56.10% | 55.86% | 0.07× | 4/query | — | 129600 / 385893 |
| 32K Single-Layer Fold | `bvtt, default` | 5.981 [5.978–6.118] | 0.349 | 5.632 | 26.99–27.04% | 18.40–18.52% | 32.46–32.48% | 24.73–24.82% | 0.80× | 1× (0.23 GB) (overflow) | 6230459 / 10641695 | 14604426 / 6648487 |
| 32K Single-Layer Fold | `bvtt, overflow-free` | 14.064 [14.032–14.113] | 0.353 | 13.695 | 100.00% | 100.00% | 100.00% | 100.00% | 2.82× | 8× (1.84 GB) | 10955545 / 19897817 | 14958664 / 6798889 |
| 8K Tight Twist | `metal-rt, 4 slots` | 4.109 [4.084–4.120] | 0.109 | 4.001 | 98.84% | 99.45% | 95.76% | 91.79% | 0.16× | 4/query | — | 32400 / 95682 |
| 8K Tight Twist | `bvtt, default` | 2.032 [2.003–2.067] | 0.095 | 1.940 | 100.00% | 82.33–82.38% | 100.00% | 82.09–82.18% | 2.95× | 1× (0.10 GB) (overflow) | 1624578 / 2027939 | 1716173 / 696962 |
| 8K Tight Twist | `bvtt, overflow-free` | 2.119 [2.115–2.132] | 0.094 | 2.025 | 100.00% | 100.00% | 100.00% | 100.00% | 3.16× | 8× (0.77 GB) | 1624578 / 2482471 | 1716173 / 895970 |
| 8K Fast Flick | `metal-rt, 4 slots` | 0.557 [0.556–0.557] | 0.108 | 0.448 | 100.00% | 100.00% | 98.22% | 98.67% | 47061.36× | 4/query | — | 19508 / 52187 |
| 8K Fast Flick | `bvtt, default` | 3.223 [3.145–3.274] | 0.096 | 3.129 | 77.80–78.26% | 76.22–80.30% | 76.79–77.08% | 76.59–78.06% | 1720.80–1845.05× | 1× (0.10 GB) (overflow) | 4246341 / 5980248 | 327876 / 177217 |
| 8K Fast Flick | `bvtt, overflow-free` | 32.694 [32.664–32.824] | 0.102 | 32.592 | 100.00% | 100.00% | 100.00% | 100.00% | 70123.05× | 64× (6.14 GB) | 46032275 / 109216270 | 327876 / 177217 |
| Coarse X-Crossing | `metal-rt, 4 slots` | 0.127 [0.127–0.128] | 0.040 | 0.088 | 100.00% | 100.00% | 100.00% | 100.00% | 0.68× | 4/query | — | 2460 / 5233 |
| Coarse X-Crossing | `bvtt, default` | 0.215 [0.214–0.252] | 0.043 | 0.173 | 100.00% | 100.00% | 100.00% | 100.00% | 2.18× | 1× (0.10 GB) | 296139 / 598326 | 16173 / 8524 |
| Coarse X-Crossing | `bvtt, overflow-free` | 0.212 [0.211–0.212] | 0.041 | 0.171 | 100.00% | 100.00% | 100.00% | 100.00% | 2.18× | 8× (0.77 GB) | 296139 / 598326 | 16173 / 8524 |
| 10K Unstructured Fold | `metal-rt, 4 slots` | 3.471 [3.467–3.518] | 0.094 | 3.377 | 97.46% | 96.28% | 51.09% | 53.90% | 0.33× | 4/query | — | 39994 / 110468 |
| 10K Unstructured Fold | `bvtt, default` | 2.145 [2.143–2.205] | 0.115 | 2.031 | 100.00% | 51.58–51.66% | 100.00% | 65.28–65.40% | 3.56× | 1× (0.10 GB) (overflow) | 2016227 / 2060648 | 1280759 / 726824 |
| 10K Unstructured Fold | `bvtt, overflow-free` | 2.506 [2.504–2.508] | 0.112 | 2.394 | 100.00% | 100.00% | 100.00% | 100.00% | 4.07× | 8× (0.77 GB) | 2016227 / 3355689 | 1280759 / 726824 |
| 12K Irregular Sleeve | `metal-rt, 4 slots` | 7.697 [7.637–7.719] | 0.099 | 7.600 | 89.66% | 92.47% | 65.93% | 66.23% | 0.10× | 4/query | — | 48000 / 138679 |
| 12K Irregular Sleeve | `bvtt, default` | 2.707 [2.700–2.731] | 0.136 | 2.571 | 51.14–51.20% | 58.62% | 51.69–51.75% | 60.24–60.25% | 1.66× | 1× (0.10 GB) (overflow) | 2007545 / 2177253 | 4552782 / 1281826 |
| 12K Irregular Sleeve | `bvtt, overflow-free` | 3.160 [3.159–3.161] | 0.130 | 3.031 | 99.75% | 100.00% | 99.82% | 100.00% | 2.92× | 8× (0.77 GB) | 2033531 / 3534726 | 4552782 / 2099250 |
| Coarse-on-Fine Contact | `metal-rt, 4 slots` | 1.962 [1.943–2.091] | 0.095 | 1.867 | 99.69% | 98.52% | 62.91% | 61.25% | 0.87× | 4/query | — | 34645 / 90996 |
| Coarse-on-Fine Contact | `bvtt, default` | 1.747 [1.734–1.890] | 0.102 | 1.643 | 100.00% | 88.68–88.83% | 100.00% | 84.89–85.02% | 5.02× | 1× (0.10 GB) (overflow) | 1961759 / 2091321 | 582174 / 359522 |
| Coarse-on-Fine Contact | `bvtt, overflow-free` | 1.899 [1.898–1.901] | 0.098 | 1.802 | 100.00% | 100.00% | 100.00% | 100.00% | 5.98× | 8× (0.77 GB) | 1961759 / 3476423 | 582174 / 359522 |
| 8K Approaching Impact | `metal-rt, 4 slots` | 0.954 [0.946–0.958] | 0.103 | 0.851 | 100.00% | 100.00% | 100.00% | 99.96% | 0.34× | 4/query | — | 23932 / 59117 |
| 8K Approaching Impact | `bvtt, default` | 0.749 [0.749–0.751] | 0.093 | 0.657 | 100.00% | 100.00% | 100.00% | 100.00% | 2.63× | 1× (0.10 GB) | 670182 / 1055453 | 559250 / 282429 |
| 8K Approaching Impact | `bvtt, overflow-free` | 0.746 [0.745–0.746] | 0.090 | 0.657 | 100.00% | 100.00% | 100.00% | 100.00% | 2.63× | 8× (0.77 GB) | 670182 / 1055453 | 559250 / 282429 |
