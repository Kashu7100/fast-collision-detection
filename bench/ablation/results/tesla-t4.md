# st-knn operator ablation, NVIDIA Tesla T4 (sm_75, 15360 MiB)

Native CUDA measurements supplied from a clean `git archive` of commit
`f13e53c7e3eabefe755c528dc849868f27248eda` on Ubuntu 24.04 x86_64,
NVIDIA driver 620.70.10, CUDA `nvcc` 13.5.37, and g++ 13.3.0. The GPU was
dedicated to this run. The default harness built 16 variants and ran five
interleaved rounds (rotating their order each round):

```bash
bash bench/ablation/run_ablation_cuda.sh
python3 bench/ablation/table.py --rounds 5 --per-scene bench/ablation/results/tesla-t4 \
    full temporal reverse jfa vt-ee cfl reservoir wide-face wide-scan remap \
    wing0 wing1 wing2 wing3 wing4 temporal+reverse+jfa
```

The 80 JSON inputs in [`tesla-t4/`](tesla-t4/) are byte-identical to the
supplied measurements. Without `--per-scene`, the generated tables agree
exactly with the supplied `t4.md` reference. `Invalid == 0` in every result
(2,080 preset-scene-round rows). Times below are sums of 13 per-scene GPU times,
median over five rounds; recall is the 13-scene average against the frozen CPU
oracle. The complete per-scene critical recall changes follow the summary tables.

The full `hash s=2` and `fast, s=6` builds take 4.2797 and 3.2640 ms,
respectively, versus 0.8665 and 0.7212 ms in the [RTX 5080 run](rtx5080.md).
Their rounded mean recall matches the RTX 5080 in all four columns for both
presets. At `hash s=2`, disabling reverse feedback saves 14.1% on T4 versus
6.8% on RTX 5080; disabling VT-derived EE saves 25.9% versus 13.9% and costs
2.59 EE critical recall points on both. Reservoir overflow matters more for
T4 VT critical recall: removing it costs 0.39 points at `hash s=2` and 0.48
at `fast, s=6`, versus 0.18 and 0.22 points on RTX 5080. In the fast budget,
removing VT-derived EE costs 17.21 EE critical recall points and removing the
CFL gate costs 9.71; both variants fall below Tier 3.

### `st-knn (hash s=2)` (5 rounds)

| Variant | GPU ms (median, range) | Δ ms | VT Crit | EE Crit | VT Top-4 | EE Top-4 | Tier | Invalid |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `full` | 4.2797 (4.2771–4.2919) |  | 99.95% | 99.90% | 99.77% | 99.57% | 2 | 0 |
| `temporal` | 4.5717 (4.5640–4.5744) | +6.8% | 98.02% (-1.93) | 99.55% (-0.35) | 98.18% (-1.59) | 99.10% (-0.47) | 3 | 0 |
| `reverse` | 3.6742 (3.6724–3.6799) | -14.1% | 99.86% (-0.09) | 99.74% (-0.16) | 99.52% (-0.24) | 99.19% (-0.38) | 2 | 0 |
| `jfa` | 3.5146 (3.5040–3.5183) | -17.9% | 99.89% (-0.06) | 99.74% (-0.16) | 99.58% (-0.18) | 98.93% (-0.64) | 2 | 0 |
| `vt-ee` | 3.1727 (3.1582–3.1860) | -25.9% | 99.95% (0.00) | 97.31% (-2.59) | 99.77% (0.00) | 96.48% (-3.09) | 3 | 0 |
| `cfl` | 4.2322 (4.2239–4.2361) | -1.1% | 98.02% (-1.92) | 97.98% (-1.92) | 97.86% (-1.91) | 97.65% (-1.92) | 3 | 0 |
| `reservoir` | 4.2595 (4.2495–4.2627) | -0.5% | 99.55% (-0.39) | 99.89% (-0.01) | 99.52% (-0.25) | 99.55% (-0.02) | 2 | 0 |
| `wide-face` | 4.2500 (4.2327–4.2580) | -0.7% | 99.95% (0.00) | 99.90% (0.00) | 99.76% (0.00) | 99.57% (0.00) | 2 | 0 |
| `wide-scan` | 4.2601 (4.2558–4.2652) | -0.5% | 99.95% (0.00) | 99.90% (0.00) | 99.77% (0.00) | 99.55% (-0.02) | 2 | 0 |
| `remap` | 4.4411 (4.4362–4.4443) | +3.8% | 99.95% (0.00) | 99.91% (+0.01) | 99.77% (0.00) | 99.57% (0.00) | 2 | 0 |
| `wing0` | 3.4064 (3.4002–3.4131) | -20.4% | 96.82% (-3.13) | 99.39% (-0.51) | 96.12% (-3.65) | 98.42% (-1.16) | 3 | 0 |
| `wing1` | 3.7935 (3.7822–3.7974) | -11.4% | 98.95% (-1.00) | 99.57% (-0.33) | 98.19% (-1.58) | 98.78% (-0.79) | 3 | 0 |
| `wing2` | 4.0523 (4.0388–4.0594) | -5.3% | 99.31% (-0.64) | 99.80% (-0.10) | 98.72% (-1.04) | 99.20% (-0.37) | 3 | 0 |
| `wing3` | 4.2399 (4.2348–4.2431) | -0.9% | 99.94% (-0.01) | 99.90% (0.00) | 99.72% (-0.04) | 99.57% (0.00) | 2 | 0 |
| `wing4` | 4.4209 (4.4137–4.4293) | +3.3% | 99.95% (0.00) | 99.91% (+0.01) | 99.77% (0.00) | 99.59% (+0.02) | 2 | 0 |
| `temporal+reverse+jfa` | 2.5107 (2.5017–2.5159) | -41.3% | 89.38% (-10.57) | 87.66% (-12.24) | 86.24% (-13.52) | 84.00% (-15.58) | — | 0 |

Recall varies across rounds (largest spread in points): `temporal` 0.03, `reverse` 0.01, `jfa` 0.01, `vt-ee` 0.02, `reservoir` 0.03, `wing0` 0.02, `wing1` 0.01, `wing2` 0.01, `temporal+reverse+jfa` 0.03.

Largest per-scene drop against `full` in points (— where no scene drops by 0.01 or more):

| Variant | VT Crit | EE Crit | VT Top-4 | EE Top-4 |
|---|---|---|---|---|
| `temporal` | -15.32 (32K Single-Layer Fold) | -1.66 (12K Irregular Sleeve) | -9.29 (32K Single-Layer Fold) | -3.04 (12K Irregular Sleeve) |
| `reverse` | -1.00 (32K Single-Layer Fold) | -0.60 (Coarse-on-Fine Contact) | -1.77 (10K Unstructured Fold) | -2.16 (10K Unstructured Fold) |
| `jfa` | -0.57 (32K Single-Layer Fold) | -1.20 (8K Tight Twist) | -1.01 (32K Single-Layer Fold) | -2.50 (32K Two-Layer Shear) |
| `vt-ee` | -0.01 (10K Unstructured Fold) | -13.85 (8K Fast Flick) | — | -14.82 (8K Fast Flick) |
| `cfl` | -25.00 (8K Fast Flick) | -25.00 (8K Fast Flick) | -24.79 (8K Fast Flick) | -25.00 (8K Fast Flick) |
| `reservoir` | -4.86 (32K Single-Layer Fold) | -0.10 (12K Irregular Sleeve) | -2.99 (32K Single-Layer Fold) | -0.17 (12K Irregular Sleeve) |
| `wide-face` | -0.02 (12K Irregular Sleeve) | -0.01 (10K Unstructured Fold) | -0.01 (12K Irregular Sleeve) | -0.02 (10K Unstructured Fold) |
| `wide-scan` | -0.01 (12K Irregular Sleeve) | -0.04 (12K Irregular Sleeve) | -0.01 (12K Irregular Sleeve) | -0.28 (12K Irregular Sleeve) |
| `remap` | — | — | — | -0.05 (12K Irregular Sleeve) |
| `wing0` | -16.16 (32K Two-Layer Shear) | -2.47 (Coarse-on-Fine Contact) | -12.16 (10K Unstructured Fold) | -3.66 (32K Single-Layer Fold) |
| `wing1` | -3.94 (32K Single-Layer Fold) | -1.96 (32K Single-Layer Fold) | -6.09 (32K Single-Layer Fold) | -3.67 (32K Single-Layer Fold) |
| `wing2` | -3.74 (32K Single-Layer Fold) | -0.51 (Coarse-on-Fine Contact) | -5.85 (32K Single-Layer Fold) | -1.70 (8K Single-Layer Fold) |
| `wing3` | -0.11 (12K Irregular Sleeve) | -0.01 (10K Unstructured Fold) | -0.32 (10K Unstructured Fold) | -0.02 (10K Unstructured Fold) |
| `wing4` | -0.01 (12K Irregular Sleeve) | — | -0.01 (12K Irregular Sleeve) | — |
| `temporal+reverse+jfa` | -34.21 (32K Single-Layer Fold) | -37.00 (8K Two-Layer Shear) | -31.37 (8K Two-Layer Shear) | -37.42 (8K Two-Layer Shear) |

Per-scene VT Crit: `full` in %, the other variants as the change in points:

| Scene | `full` | `temporal` | `reverse` | `jfa` | `vt-ee` | `cfl` | `reservoir` | `wide-face` | `wide-scan` | `remap` | `wing0` | `wing1` | `wing2` | `wing3` | `wing4` | `temporal+reverse+jfa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.77 | -1.75 | -1.74 | 0.00 | 0.00 | -25.93 |
| 8K Folding Impact | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8K Single-Layer Fold | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -2.42 | -0.19 | 0.00 | 0.00 | 0.00 | -5.69 |
| 8K Rotated Crossing | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.24 | 0.00 | 0.00 | 0.00 | 0.00 | -9.16 |
| 32K Two-Layer Shear | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -16.16 | -1.49 | -1.49 | 0.00 | 0.00 | -23.58 |
| 32K Single-Layer Fold | 99.90 | -15.32 | -1.00 | -0.57 | 0.00 | 0.00 | -4.86 | 0.00 | -0.01 | 0.00 | -3.94 | -3.94 | -3.74 | 0.00 | 0.00 | -34.21 |
| 8K Tight Twist | 99.98 | -0.88 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.09 | -0.06 | -0.06 | 0.00 | 0.00 | -1.80 |
| 8K Fast Flick | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | -25.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.82 | -0.45 | 0.00 | 0.00 | 0.00 | 0.00 |
| Coarse X-Crossing | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.11 | -0.03 | 0.00 | 0.00 | 0.00 | -0.72 |
| 10K Unstructured Fold | 99.98 | -1.48 | -0.01 | -0.02 | -0.01 | -0.01 | -0.10 | 0.00 | -0.01 | 0.00 | -7.70 | -2.50 | -0.45 | -0.02 | -0.01 | -14.80 |
| 12K Irregular Sleeve | 99.46 | -3.88 | -0.12 | -0.18 | 0.00 | -0.01 | -0.14 | -0.02 | -0.01 | +0.02 | -1.41 | -0.96 | -0.43 | -0.11 | -0.01 | -13.78 |
| Coarse-on-Fine Contact | 100.00 | -3.47 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.20 | -1.63 | -0.35 | -0.01 | 0.00 | -7.71 |
| 8K Approaching Impact | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.78 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Per-scene EE Crit: `full` in %, the other variants as the change in points:

| Scene | `full` | `temporal` | `reverse` | `jfa` | `vt-ee` | `cfl` | `reservoir` | `wide-face` | `wide-scan` | `remap` | `wing0` | `wing1` | `wing2` | `wing3` | `wing4` | `temporal+reverse+jfa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 100.00 | 0.00 | 0.00 | 0.00 | -0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -37.00 |
| 8K Folding Impact | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.35 |
| 8K Single-Layer Fold | 100.00 | 0.00 | 0.00 | 0.00 | -0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.01 | -0.01 | 0.00 | 0.00 | 0.00 | -8.17 |
| 8K Rotated Crossing | 99.99 | 0.00 | 0.00 | 0.00 | -0.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -15.96 |
| 32K Two-Layer Shear | 100.00 | 0.00 | 0.00 | 0.00 | -2.45 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.22 | 0.00 | 0.00 | 0.00 | 0.00 | -26.14 |
| 32K Single-Layer Fold | 99.93 | -0.01 | 0.00 | -0.01 | -0.21 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.97 | -1.96 | -0.43 | 0.00 | 0.00 | -13.20 |
| 8K Tight Twist | 99.97 | -0.28 | -0.54 | -1.20 | -0.24 | 0.00 | -0.01 | 0.00 | 0.00 | 0.00 | -0.18 | -0.15 | -0.03 | 0.00 | 0.00 | -3.55 |
| 8K Fast Flick | 100.00 | 0.00 | 0.00 | 0.00 | -13.85 | -25.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Coarse X-Crossing | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.03 | 0.00 | 0.00 | 0.00 | 0.00 | -2.33 |
| 10K Unstructured Fold | 99.70 | -1.53 | -0.51 | -0.20 | -5.36 | 0.00 | -0.04 | -0.01 | 0.00 | +0.09 | -1.13 | -0.53 | -0.20 | -0.01 | 0.00 | -20.11 |
| 12K Irregular Sleeve | 99.49 | -1.66 | -0.39 | -0.52 | -8.31 | 0.00 | -0.10 | -0.01 | -0.04 | 0.00 | -0.61 | -0.43 | -0.20 | 0.00 | +0.01 | -12.95 |
| Coarse-on-Fine Contact | 99.63 | -1.07 | -0.60 | -0.12 | -1.94 | +0.01 | +0.01 | +0.01 | 0.00 | 0.00 | -2.47 | -1.18 | -0.51 | +0.01 | +0.08 | -15.48 |
| 8K Approaching Impact | 100.00 | 0.00 | 0.00 | 0.00 | -0.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.02 | 0.00 | 0.00 | 0.00 | 0.00 | -3.90 |

### `st-knn (fast, s=6)` (5 rounds)

| Variant | GPU ms (median, range) | Δ ms | VT Crit | EE Crit | VT Top-4 | EE Top-4 | Tier | Invalid |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `full` | 3.2640 (3.2530–3.2661) |  | 99.92% | 99.77% | 99.60% | 98.98% | 2 | 0 |
| `temporal` | 3.3410 (3.3350–3.3504) | +2.4% | 96.86% (-3.05) | 98.42% (-1.35) | 96.50% (-3.10) | 96.06% (-2.92) | 3 | 0 |
| `reverse` | 2.6446 (2.6408–2.6493) | -19.0% | 99.79% (-0.13) | 99.57% (-0.19) | 99.15% (-0.44) | 98.37% (-0.61) | 2 | 0 |
| `jfa` | 2.9492 (2.9439–2.9541) | -9.6% | 99.48% (-0.44) | 99.63% (-0.14) | 98.84% (-0.76) | 98.09% (-0.89) | 3 | 0 |
| `vt-ee` | 2.2858 (2.2744–2.2948) | -30.0% | 99.92% (0.00) | 82.56% (-17.21) | 99.60% (0.00) | 83.30% (-15.68) | — | 0 |
| `cfl` | 2.8208 (2.8146–2.8238) | -13.6% | 89.96% (-9.96) | 90.06% (-9.71) | 89.49% (-10.11) | 89.06% (-9.92) | — | 0 |
| `reservoir` | 3.2436 (3.2401–3.2539) | -0.6% | 99.43% (-0.48) | 99.75% (-0.02) | 99.29% (-0.31) | 98.83% (-0.15) | 3 | 0 |
| `wide-face` | 3.2344 (3.2288–3.2370) | -0.9% | 99.92% (0.00) | 99.77% (0.00) | 99.59% (0.00) | 98.98% (0.00) | 2 | 0 |
| `wide-scan` | 3.2629 (3.2603–3.2702) | -0.0% | 99.92% (0.00) | 99.77% (0.00) | 99.60% (0.00) | 98.98% (0.00) | 2 | 0 |
| `remap` | 3.3966 (3.3883–3.3996) | +4.1% | 99.92% (0.00) | 99.77% (0.00) | 99.60% (0.00) | 98.98% (0.00) | 2 | 0 |
| `wing0` | 2.8128 (2.8048–2.8190) | -13.8% | 91.41% (-8.51) | 97.93% (-1.83) | 90.07% (-9.53) | 96.99% (-1.99) | — | 0 |
| `wing1` | 3.1535 (3.1506–3.1570) | -3.4% | 97.61% (-2.30) | 99.36% (-0.41) | 96.42% (-3.18) | 98.29% (-0.69) | 3 | 0 |
| `wing2` | 3.4139 (3.4051–3.4162) | +4.6% | 99.12% (-0.80) | 99.74% (-0.03) | 98.20% (-1.39) | 98.98% (0.00) | 3 | 0 |
| `wing3` | 3.6027 (3.5893–3.6064) | +10.4% | 99.92% (0.00) | 99.86% (+0.09) | 99.60% (0.00) | 99.41% (+0.43) | 2 | 0 |
| `wing4` | 3.7618 (3.7566–3.7638) | +15.3% | 99.93% (+0.01) | 99.87% (+0.10) | 99.66% (+0.06) | 99.44% (+0.46) | 2 | 0 |
| `temporal+reverse+jfa` | 1.5252 (1.5162–1.5319) | -53.3% | 74.88% (-25.04) | 73.12% (-26.65) | 73.03% (-26.57) | 69.18% (-29.80) | — | 0 |

Recall varies across rounds (largest spread in points): `full` 0.01, `temporal` 0.04, `reverse` 0.02, `jfa` 0.01, `vt-ee` 0.06, `cfl` 0.01, `reservoir` 0.05, `wide-face` 0.01, `wide-scan` 0.01, `remap` 0.01, `wing0` 0.02, `wing1` 0.02, `temporal+reverse+jfa` 0.03.

Largest per-scene drop against `full` in points (— where no scene drops by 0.01 or more):

| Variant | VT Crit | EE Crit | VT Top-4 | EE Top-4 |
|---|---|---|---|---|
| `temporal` | -21.08 (32K Single-Layer Fold) | -5.90 (32K Single-Layer Fold) | -12.90 (32K Single-Layer Fold) | -16.26 (32K Two-Layer Shear) |
| `reverse` | -1.53 (32K Single-Layer Fold) | -0.74 (10K Unstructured Fold) | -3.10 (10K Unstructured Fold) | -3.81 (10K Unstructured Fold) |
| `jfa` | -5.61 (32K Single-Layer Fold) | -0.83 (8K Tight Twist) | -8.92 (32K Single-Layer Fold) | -5.53 (32K Two-Layer Shear) |
| `vt-ee` | — | -69.24 (8K Approaching Impact) | — | -69.54 (8K Approaching Impact) |
| `cfl` | -100.00 (8K Approaching Impact) | -100.00 (8K Approaching Impact) | -99.99 (8K Approaching Impact) | -100.00 (8K Approaching Impact) |
| `reservoir` | -5.99 (32K Single-Layer Fold) | -0.17 (12K Irregular Sleeve) | -3.66 (32K Single-Layer Fold) | -1.68 (32K Two-Layer Shear) |
| `wide-face` | -0.02 (12K Irregular Sleeve) | -0.01 (10K Unstructured Fold) | -0.04 (10K Unstructured Fold) | -0.02 (Coarse-on-Fine Contact) |
| `wide-scan` | — | -0.01 (8K Tight Twist) | — | -0.01 (8K Tight Twist) |
| `remap` | -0.01 (10K Unstructured Fold) | -0.04 (12K Irregular Sleeve) | — | -0.11 (12K Irregular Sleeve) |
| `wing0` | -35.83 (32K Two-Layer Shear) | -12.33 (32K Two-Layer Shear) | -23.06 (32K Two-Layer Shear) | -6.47 (32K Two-Layer Shear) |
| `wing1` | -6.28 (32K Two-Layer Shear) | -2.46 (32K Single-Layer Fold) | -7.72 (32K Single-Layer Fold) | -4.11 (32K Single-Layer Fold) |
| `wing2` | -4.77 (32K Single-Layer Fold) | -0.64 (Coarse-on-Fine Contact) | -7.43 (32K Single-Layer Fold) | -0.45 (Coarse-on-Fine Contact) |
| `wing3` | — | — | — | — |
| `wing4` | — | — | — | — |
| `temporal+reverse+jfa` | -53.60 (32K Single-Layer Fold) | -55.55 (8K Two-Layer Shear) | -53.49 (Coarse X-Crossing) | -54.82 (8K Two-Layer Shear) |

Per-scene VT Crit: `full` in %, the other variants as the change in points:

| Scene | `full` | `temporal` | `reverse` | `jfa` | `vt-ee` | `cfl` | `reservoir` | `wide-face` | `wide-scan` | `remap` | `wing0` | `wing1` | `wing2` | `wing3` | `wing4` | `temporal+reverse+jfa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 100.00 | -1.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -14.26 | -4.17 | -1.74 | 0.00 | 0.00 | -43.26 |
| 8K Folding Impact | 100.00 | -0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.52 | -0.04 | 0.00 | 0.00 | 0.00 | -50.00 |
| 8K Single-Layer Fold | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -12.40 | -2.11 | 0.00 | 0.00 | 0.00 | -16.89 |
| 8K Rotated Crossing | 100.00 | -0.91 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -12.44 | -2.77 | -0.68 | 0.00 | 0.00 | -28.51 |
| 32K Two-Layer Shear | 100.00 | -0.46 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -35.83 | -6.28 | -1.49 | 0.00 | 0.00 | -33.43 |
| 32K Single-Layer Fold | 99.85 | -21.08 | -1.53 | -5.61 | 0.00 | -2.87 | -5.99 | 0.00 | +0.01 | +0.01 | -4.99 | -5.00 | -4.77 | 0.00 | +0.01 | -53.60 |
| 8K Tight Twist | 99.98 | -0.84 | -0.02 | 0.00 | 0.00 | -0.10 | -0.01 | 0.00 | 0.00 | 0.00 | -0.10 | -0.06 | -0.05 | 0.00 | 0.00 | -3.07 |
| 8K Fast Flick | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | -25.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.82 | -0.46 | 0.00 | 0.00 | 0.00 | 0.00 |
| Coarse X-Crossing | 100.00 | -3.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.73 | -0.43 | -0.03 | 0.00 | 0.00 | -50.86 |
| 10K Unstructured Fold | 99.95 | -1.88 | -0.02 | -0.04 | 0.00 | -0.09 | -0.08 | 0.00 | 0.00 | -0.01 | -14.68 | -4.71 | -0.79 | 0.00 | +0.02 | -18.19 |
| 12K Irregular Sleeve | 99.18 | -5.47 | -0.16 | -0.04 | 0.00 | -1.32 | -0.20 | -0.02 | 0.00 | +0.02 | -1.58 | -1.05 | -0.43 | 0.00 | +0.12 | -15.93 |
| Coarse-on-Fine Contact | 99.98 | -4.22 | -0.01 | -0.01 | 0.00 | -0.06 | 0.00 | 0.00 | 0.00 | 0.00 | -9.15 | -2.26 | -0.39 | 0.00 | +0.01 | -11.72 |
| 8K Approaching Impact | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | -100.00 | 0.00 | 0.00 | 0.00 | 0.00 | -2.12 | -0.62 | 0.00 | 0.00 | 0.00 | 0.00 |

Per-scene EE Crit: `full` in %, the other variants as the change in points:

| Scene | `full` | `temporal` | `reverse` | `jfa` | `vt-ee` | `cfl` | `reservoir` | `wide-face` | `wide-scan` | `remap` | `wing0` | `wing1` | `wing2` | `wing3` | `wing4` | `temporal+reverse+jfa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 100.00 | -0.41 | 0.00 | 0.00 | -18.98 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -2.60 | 0.00 | 0.00 | 0.00 | 0.00 | -55.55 |
| 8K Folding Impact | 100.00 | 0.00 | 0.00 | 0.00 | -1.80 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 | -51.05 |
| 8K Single-Layer Fold | 100.00 | 0.00 | 0.00 | 0.00 | -7.13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.23 | -0.04 | 0.00 | 0.00 | 0.00 | -16.67 |
| 8K Rotated Crossing | 99.99 | 0.00 | 0.00 | 0.00 | -8.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -29.13 |
| 32K Two-Layer Shear | 100.00 | 0.00 | 0.00 | 0.00 | -57.21 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -12.33 | -0.38 | 0.00 | 0.00 | 0.00 | -33.21 |
| 32K Single-Layer Fold | 99.51 | -5.90 | 0.00 | -0.01 | -9.25 | -0.08 | -0.01 | 0.00 | 0.00 | 0.00 | -2.47 | -2.46 | +0.06 | +0.41 | +0.41 | -39.11 |
| 8K Tight Twist | 99.68 | -1.80 | -0.42 | -0.83 | -1.45 | -0.06 | -0.05 | 0.00 | -0.01 | 0.00 | -0.10 | -0.12 | +0.11 | +0.19 | +0.17 | -5.44 |
| 8K Fast Flick | 100.00 | 0.00 | 0.00 | 0.00 | -17.15 | -25.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Coarse X-Crossing | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.06 | 0.00 | 0.00 | 0.00 | 0.00 | -52.68 |
| 10K Unstructured Fold | 99.29 | -3.03 | -0.74 | -0.23 | -14.39 | -0.14 | -0.03 | -0.01 | 0.00 | +0.07 | -1.67 | -0.48 | +0.05 | +0.32 | +0.32 | -23.92 |
| 12K Irregular Sleeve | 99.04 | -4.27 | -0.66 | -0.54 | -12.62 | -0.69 | -0.17 | 0.00 | 0.00 | -0.04 | -0.52 | -0.31 | 0.00 | +0.23 | +0.27 | -19.16 |
| Coarse-on-Fine Contact | 99.47 | -2.09 | -0.70 | -0.15 | -5.80 | -0.29 | 0.00 | 0.00 | -0.01 | 0.00 | -3.74 | -1.55 | -0.64 | +0.06 | +0.14 | -20.48 |
| 8K Approaching Impact | 100.00 | 0.00 | 0.00 | 0.00 | -69.24 | -100.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
