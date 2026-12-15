"""Validate the two controls and summarize the archived Suite v3 measurements."""

import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_csv(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def controls():
    rows = read_csv("trace.csv")
    by_key = {(r["mode"], int(r["k"]), r["case"], int(r["step"])): r for r in rows}
    require(len(rows) == len(by_key) == 250, "incomplete control traces")
    for k in (4, 8):
        for mode in ("default", "stride1", "high", "spatial", "bvh8"):

            def get(case, j, mode=mode, k=k):
                return by_key[mode, k, case, j]

            for case, end in [("cold-022", 5), ("cold-024", 5), ("return-022", 8)]:
                trace = [get(case, j) for j in range(end + 2)]
                slow_miss = mode == "default" and case != "cold-024"
                for j, row in enumerate(trace):
                    inside = abs(float(row["gap_r"])) < 1
                    missed = mode == "default" and (
                        j == end - 1 or (j == end and slow_miss)
                    )
                    expected = ("6", "9") if inside and not missed else ("0", "0")
                    require((row["vt"], row["ee"]) == expected, row)
                require(
                    trace[end]["released_mm"] == ("-2.10" if slow_miss else "0.15"),
                    trace[end],
                )
            seventh = get("return-022", 7)
            require((seventh["window_vt"], seventh["window_ee"]) == ("6", "9"), seventh)
            grid = get("grid", 0)
            faces = set(map(int, grid["vertex24_faces"].split()))
            require(len(faces) == k and (72 in faces) == (k == 8), grid)
            require({16, 28, 43, 55} <= faces, grid)
            if mode in ("default", "stride1"):
                require(
                    get("cold-022", 5)["refresh_flag"] == str(int(mode == "stride1")),
                    mode,
                )
    print("Controls verified across two widths, five configurations and four inputs.")


def quality(k):
    rows = [r for r in read_csv("scores.csv") if int(r["k"]) == k]
    names = {r["scene"] for r in rows}
    labels = {(r["scene"], r["backend"]) for r in rows}
    require(
        len(names) == 13
        and len(rows) == 26
        and labels
        == {(s, b) for s in names for b in ("meshlet-warp-spatial", "warp-bvh8")},
        "score coverage",
    )
    for r in rows:
        require(int(r["invalid"]) == 0, r)
        recall = {a: float(x) for a, x in r.items() if a.startswith(("vt_", "ee_"))}
        require(len(recall) == 8 and all(0 <= x <= 1 for x in recall.values()), r)
        if min(recall.values()) < 1:
            require(
                r["backend"] == "warp-bvh8"
                and k == 4
                and r["scene"] == "8K Rotated Crossing",
                r,
            )
            print(
                "Recall below one",
                k,
                r["backend"],
                r["scene"],
                {a: x for a, x in recall.items() if x < 1},
            )
    return sorted(names)


def gain(a, b):
    return 100 * (1 - a / b)


def interval(a, b):
    rng = random.Random(236)

    def paired(v):
        return [x + y for x, y in zip(v[::2], v[1::2])]

    x, y = paired(a), paired(b)
    values = []
    for _ in range(10000):
        ids = rng.choices(range(10), k=10)
        values.append(gain(sum(x[i] for i in ids), sum(y[i] for i in ids)))
    values.sort()
    return values[249], values[9749]


def timing(rows, k):
    names = quality(k)
    a, b = [0.0] * 20, [0.0] * 20
    times = {}
    for scene in names:
        group = [r for r in rows if r["k"] == k and r["name"] == scene]
        require([r["j"] for r in group] == list(range(20)), scene)
        for j, row in enumerate(group):
            s = row["samples"]
            require(set(s) == {"L", "final", "V"} and row["matched"] > 5, row)
            require(
                all(
                    len(v) == 3 and all(math.isfinite(t) and t > 0 for t in v)
                    for v in s.values()
                ),
                row,
            )
            if j % 2:
                require(list(s) == list(group[j - 1]["samples"])[::-1], row)
            a[j] += median(s["final"])
            b[j] += median(s["V"])
        times[scene] = [
            mean(median(r["samples"][t]) for r in group) for t in ("final", "V")
        ]
    x, y = mean(a), mean(b)
    lo, hi = interval(a, b)
    wins = sum(u < v for u, v in times.values())
    print(
        f"K={k} spatial {x:.5f} ms, BVH8 {y:.5f} ms, reduction {gain(x, y):.5f}% [{lo:.5f}, {hi:.5f}], wins {wins}/13"
    )
    print(
        "scene                           spatial_ms  bvh8_ms  reduction_pct  if_omitted_pct"
    )
    for scene, (u, v) in times.items():
        print(
            f"{scene:32} {u:9.5f} {v:8.5f} {gain(u, v):14.5f} {gain(x - u, y - v):15.5f}"
        )


if __name__ == "__main__":
    controls()
    for filename in ("timing.jsonl", "repeat.jsonl"):
        print(filename)
        rows = [json.loads(line) for line in (ROOT / filename).read_text().splitlines()]
        require(len(rows) == 520, "unexpected timing coverage")
        for k in (4, 8):
            timing(rows, k)
