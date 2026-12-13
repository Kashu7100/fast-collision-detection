"""Summarize bench/ablation/run_ablation_cuda.sh: two Markdown tables per st-knn preset.

The first table gives GPU ms as the sum of the 13 per-scene medians (the scoreboard's number),
median over rounds with the min-max range, and recall as the scene average. Tier applies the
scoreboard thresholds to the unrounded averages (Tier 2: VT and EE crit >= 99.5%, Tier 3: >= 95%).
The second table names, per variant, the scene whose recall drops the most, with per-scene recall
averaged over rounds; --per-scene adds every scene's critical recall. Deltas are against `full`.

    python3 bench/ablation/table.py --rounds N [--per-scene] OUT_DIR VARIANT [VARIANT ...]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

PRESETS = ("st-knn (hash s=2)", "st-knn (fast, s=6)")
METRICS = ("vt_crit", "ee_crit", "vt_top4", "ee_top4")
SCENES = 13


def load(out_dir, variant, rounds):
    """Per preset: list over rounds of {scene name: result row}."""
    per = {p: [] for p in PRESETS}
    for r in range(1, rounds + 1):
        path = out_dir / f"{variant}.r{r}.json"
        scenes = json.loads(path.read_text())["scenes"]
        if len(scenes) != SCENES:
            sys.exit(f"{path}: {len(scenes)} scenes, expected {SCENES}")
        for preset in PRESETS:
            rows = {}
            for sc in scenes:
                hits = [res for res in sc["results"] if res["backend"] == preset]
                if len(hits) != 1:
                    sys.exit(f"{path}: {len(hits)} rows for {preset} on {sc['name']}, expected 1")
                rows[sc["name"]] = hits[0]
            if len(rows) != SCENES:
                sys.exit(f"{path}: scene names repeat")
            per[preset].append(rows)
    return per


def tier(vt, ee):
    if vt == 100.0 and ee == 100.0:
        return "1"
    if vt >= 99.5 and ee >= 99.5:
        return "2"
    if vt >= 95.0 and ee >= 95.0:
        return "3"
    return "—"


def points(delta):
    return "0.00" if abs(delta) < 0.005 else f"{delta:+.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--per-scene", action="store_true", help="also print every scene's critical recall per variant")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("variants", nargs="+")
    args = ap.parse_args()
    if "full" not in args.variants:
        sys.exit("the table needs the `full` variant as its reference row")

    data = {v: load(args.out_dir, v, args.rounds) for v in args.variants}
    names = list(data["full"][PRESETS[0]][0])   # Suite order
    for v in args.variants:
        for preset in PRESETS:
            if any(sorted(rows) != sorted(names) for rows in data[v][preset]):
                sys.exit(f"`{v}` scores other scenes than `full`")

    for preset in PRESETS:
        times = {v: [sum(row["gpu_ms"] for row in rows.values()) for rows in data[v][preset]]
                 for v in args.variants}
        # Recall per round (scene average) and per scene (round average), each per metric.
        round_acc = {v: [[statistics.fmean(rows[s][m] for s in names) for m in METRICS] for rows in data[v][preset]]
                     for v in args.variants}
        scene_acc = {v: {s: [statistics.fmean(rows[s][m] for rows in data[v][preset]) for m in METRICS]
                         for s in names}
                     for v in args.variants}
        acc = {v: [statistics.fmean(ra[i] for ra in round_acc[v]) for i in range(len(METRICS))]
               for v in args.variants}
        ref_ms = statistics.median(times["full"])

        print(f"\n### `{preset}` ({args.rounds} rounds)\n")
        print("| Variant | GPU ms (median, range) | Δ ms | VT Crit | EE Crit | VT Top-4 | EE Top-4 | Tier | Invalid |")
        print("|---|---:|---:|---:|---:|---:|---:|:---:|---:|")
        unstable = []
        for v in args.variants:
            ms = statistics.median(times[v])
            spread = max(max(ra[i] for ra in round_acc[v]) - min(ra[i] for ra in round_acc[v])
                         for i in range(len(METRICS)))
            if spread >= 0.005:
                unstable.append(f"`{v}` {spread:.2f}")
            cells = [f"{a:.2f}%" if v == "full" else f"{a:.2f}% ({points(a - b)})" for a, b in zip(acc[v], acc["full"])]
            dms = "" if v == "full" else f"{100.0 * (ms - ref_ms) / ref_ms:+.1f}%"
            invalid = sum(row["invalid"] for rows in data[v][preset] for row in rows.values())
            print(f"| `{v}` | {ms:.4f} ({min(times[v]):.4f}–{max(times[v]):.4f}) | {dms} | "
                  + " | ".join(cells) + f" | {tier(acc[v][0], acc[v][1])} | {invalid} |")
        if unstable:
            print("\nRecall varies across rounds (largest spread in points): " + ", ".join(unstable) + ".")

        print("\nLargest per-scene drop against `full` in points (— where no scene drops by 0.01 or more):\n")
        print("| Variant | VT Crit | EE Crit | VT Top-4 | EE Top-4 |")
        print("|---|---|---|---|---|")
        for v in args.variants:
            if v == "full":
                continue
            cells = []
            for i in range(len(METRICS)):
                drop, scene = min((scene_acc[v][s][i] - scene_acc["full"][s][i], s) for s in names)
                cells.append(f"{drop:+.2f} ({scene})" if drop <= -0.005 else "—")
            print(f"| `{v}` | " + " | ".join(cells) + " |")

        if args.per_scene:
            others = [v for v in args.variants if v != "full"]
            for i, label in ((0, "VT Crit"), (1, "EE Crit")):
                print(f"\nPer-scene {label}: `full` in %, the other variants as the change in points:\n")
                print("| Scene | `full` | " + " | ".join(f"`{v}`" for v in others) + " |")
                print("|---|---:|" + "---:|" * len(others))
                for s in names:
                    ref = scene_acc["full"][s][i]
                    print(f"| {s} | {ref:.2f} | " + " | ".join(points(scene_acc[v][s][i] - ref) for v in others) + " |")


if __name__ == "__main__":
    main()
