#!/usr/bin/env python3
"""Prints the tables in README.md from the output of run.sh, and writes trace.csv and trace_split.txt.

    python bench/failure_modes/crowded_slots/summarize.py .build/crowded-slots-out
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot  # noqa: E402


def load(path):
    return [json.loads(line) for line in open(path)] if path.exists() else []


def crossed(r):
    return bool(r["worst"] or r.get("swept_vt"))


def main():
    out = Path(sys.argv[1])

    print("## Closed loop (3 frames, starting 12.0 mm apart)\n")
    print("| Detector | Runs crossing | Swept VT sign changes | Frame-end edges through a triangle | First search | Dropped rows | Detector overflow |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    by = defaultdict(list)
    for r in load(out / "loop/results.jsonl"):
        by[r["arm"]].append(r)
    for arm, rs in by.items():
        sw = sorted({r.get("swept_vt") for r in rs if r.get("swept_vt") is not None})
        fe = sorted({r["worst"] for r in rs})
        first = sorted({r.get("first_swept_search") for r in rs if r.get("first_swept_search") is not None})
        rng = lambda v: "–" if not v else (f"{v[0]}" if len(v) == 1 else f"{v[0]}–{v[-1]}")  # noqa: E731
        print(f"| {arm} | {sum(map(crossed, rs))}/{len(rs)} | {rng(sw)} | {rng(fe)} | {rng(first)} | "
              f"{sum(r['dropped_rows'] for r in rs)} | {sum(r['detector_overflow'] or 0 for r in rs) if rs[0]['detector_overflow'] is not None else '–'} |")

    for r in load(out / "rows128/results.jsonl"):
        print(f"\nNewton's own detector with its default 128 rows dropped {r['dropped_rows']:,} entries over "
              f"{r['searches']} searches ({r['worst']} frame-end crossings, {r['swept_vt']} swept).")

    print("\n## First divergence, searches 3 to 8 (positions identical in every arm through search 6)\n")
    for a in ("bvh8k4", "bvh8k8", "hash-s1k4", "meshletk4", "meshletk8"):
        p = out / f"trace/{a}.csv"
        if not p.exists():
            continue
        print(f"{a}:")
        print("| Search | Closest pair between sheets (mm) | VT pairs between sheets within r / emitted | EE within r / emitted | "
              "Within 2 mm | Top-4 VT, EE (one step / three steps) | Critical VT, EE (three steps) |")
        print("|---:|---:|---:|---:|---:|---|---|")
        for row in list(csv.DictReader(open(p)))[3:9]:
            f = lambda k: float(row[k])  # noqa: E731
            print(f"| {row['search']} | {f('cross_min_mm'):.3f} | {row['vt_cross_r']} / {row['vt_cross_r_emitted']} | "
                  f"{row['ee_cross_r']} / {row['ee_cross_r_emitted']} | {int(row['vt_cross_margin']) + int(row['ee_cross_margin'])} | "
                  f"{f('vt_top4_1'):.4f}, {f('ee_top4_1'):.4f} / {f('vt_top4_3'):.4f}, {f('ee_top4_3'):.4f} | "
                  f"{f('vt_crit_3'):.4f}, {f('ee_crit_3'):.4f} |")
        print()

    # The small trace kept next to this script: every scored column for searches 3 to 8 of each recorded
    # detector, and the never-qualified / missed split at search 6.
    here = Path(__file__).resolve().parent
    with open(here / "trace.csv", "w", newline="") as fh:
        w = None
        for p in sorted((out / "trace").glob("*.csv")):
            for row in list(csv.DictReader(open(p)))[3:9]:
                if w is None:
                    w = csv.DictWriter(fh, ["detector", *row])
                    w.writeheader()
                w.writerow({"detector": p.stem, **row})
    if (out / "trace/split.txt").exists():
        (here / "trace_split.txt").write_text((out / "trace/split.txt").read_text())
    if (out / "trace/reuse.txt").exists():
        print("## Meshlet at K=8: replayed positions\n")
        print((out / "trace/reuse.txt").read_text())

    print("## Starting height (exact BVH8)\n")
    print("| Start (mm) | Height of B above A at the last search before they meet (mm) | K=4 | K=8 |")
    print("|---:|---:|---|---|")
    rows = defaultdict(dict)
    res = load(out / "phase/results.jsonl")
    for f in sorted((out / "phase").glob("*bvh8k*.npz")):
        tag, k = f.stem.split("-bvh8k")
        g0 = float(tag[1:])
        r = [x for x in res if x["gap0"] == g0 and x["arm"] == f"bvh8:{k}"][-1]
        rows[g0]["x"] = plot.last_blind(plot.gaps(f))
        rows[g0][k] = "crossed" if crossed(r) else "–"
    for g0, d in sorted(rows.items()):
        print(f"| {g0 * 1e3:.1f} | {d['x']:.2f} | {d.get('4', '')} | {d.get('8', '')} |")

    for name, key, label in (("spacing", "h", "Edge length h (mm)"), ("speed", "v0", "Starting speed (m/s)")):
        print(f"\n## {name.capitalize()} (exact BVH8, K=4): starting heights that crossed\n")
        print(f"| {label} | Crossed | Of |")
        print("|---:|---:|---:|")
        agg = defaultdict(list)
        for r in load(out / f"{name}/results.jsonl"):
            agg[r[key]].append(r)
        for v, rs in sorted(agg.items()):
            hit = [f"{r['gap0'] * 1e3:.1f}" for r in rs if crossed(r)]
            shown = v * 1e3 if key == "h" else v
            print(f"| {shown:g} | {len(hit)} ({', '.join(hit) or 'none'}) | {len(rs)} |")

    print("\n## Sheet size (exact BVH8, three frames)\n")
    for r in load(out / "size/results.jsonl"):
        k = int(r["arm"].split(":")[1])
        print(f"- n {r['n']} ({r['capacity'][0] // (2 * k)} vertices per sheet), {r['arm']}: "
              f"{'crossed' if crossed(r) else 'no crossing'}")

    print("\n## Fine-crumple spacing, right triangles (h = 3.352 mm)\n")
    agg = defaultdict(list)
    for r in load(out / "right/results.jsonl"):
        agg[r["arm"]].append(r)
    for arm, rs in agg.items():
        print(f"- {arm}: {sum(map(crossed, rs))} of {len(rs)} starting heights crossed")


if __name__ == "__main__":
    main()
