"""Validate ST-kNN world coverage and report timing and CPU-reference deltas."""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, median

MODES = ("direct", "graph", "record", "bounded", "native", "tail")
STEPS = range(6, 30)
AUDIT = ("rot,step,world,k,refresh,mode,vt,ee,vt_miss,ee_miss,cvt_miss,"
         "cee_miss,cvt_slots,cee_slots").split(",")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quality(rows, modes):
    """Count excess and fewer misses separately per sample and primitive type."""
    for mode in modes:
        data = {key: v for (m, key), v in rows.items() if m == mode}
        worse, better = [0, 0], [0, 0]
        for key, v in data.items():
            ref = rows["direct", key]
            require(v[4:] == ref[4:], ("reference changed", key))
            for c in range(4):
                worse[c // 2] += max(0, v[c] - ref[c])
                better[c // 2] += max(0, ref[c] - v[c])
        names = ("vt_miss", "ee_miss", "cvt_miss", "cee_miss", "cvt_slots", "cee_slots")
        yield dict(mode=mode, samples=len(data),
                   **{k: sum(v[i] for v in data.values()) for i, k in enumerate(names)},
                   topk_lost=worse[0], topk_gained=better[0],
                   critical_lost=worse[1], critical_gained=better[1])


def check_audit(path, length):
    rows, truth = {}, {}
    modes = ("direct", "graph", "native")
    with path.open() as f:
        reader = csv.reader(f)
        require(next(reader, None) == AUDIT, path)
        for line in reader:
            require(len(line) == len(AUDIT), path)
            m = line.pop(5)
            r, t, w, k, refresh, v, e, vm, em, a, b, c, d = map(int, line)
            key = (m, (r, t, w))
            require(key not in rows and k == (r + w) % 11, key)
            require(refresh == int(t % 2 == 0 or k >= 5), key)
            require(min(v, e, vm, em, a, b, c, d) >= 0 and a <= min(c, vm) and b <= min(d, em), key)
            require(k != 0 or v == e == a == b == vm == em == c == d == 0, key)
            require(c - a <= v and d - b <= e, key)
            require(truth.setdefault((k, t), (c, d)) == (c, d), key)
            rows[key] = (vm, em, a, b, c, d)
    want = {(m, (r, t, w)) for m, r, t, w in product(modes, (0, 3), range(length), range(11))
            if t < 24 or (m != "graph" and (t % 17 == 0 or t == length - 1))}
    require(set(rows) == want, ("incomplete audit", path))
    return list(quality(rows, modes))


def read_run(path, n, repeats):
    times, scores, truth = {}, {}, {}
    metadata = None
    with path.open() as f:
        for line in csv.reader(f):
            require(line and line[0] in ("M", "T", "Q"), path)
            if line[0] == "M":
                require(metadata is None and len(line) == 9 and int(line[8]) > 0, path)
                metadata = tuple(map(float, line[1:]))
                require(all(math.isfinite(x) and x >= 0 for x in metadata), path)
                base, init, bound, ready, bind, setup, compact, size = metadata
                require(init > base and ready >= bound >= init and bind > 0 and setup > 0, path)
                require(compact in (0, 1) and size % n == 0, path)
                continue
            tag, mode, i, step, *values = line
            i, step = int(i), int(step)
            if tag == "T":
                key = (mode, i, step)
                require(key not in times and len(values) == 7, key)
                a = tuple(map(float, values))
                require(all(math.isfinite(v) and v >= 0 for v in a), key)
                upload, host, gpu, wall, warmup, cycle, wait = a
                require(wall > 0 and gpu > 0 and wall + .002 >= host + wait, key)
                times[key] = a
            else:
                key = (mode, (i, step))
                require(key not in scores and len(values) == 10, key)
                v, e, vh, vt, eh, et, ah, at, bh, bt = map(int, values)
                require(0 <= ah <= vh <= v and ah <= at <= vt and vh <= vt, key)
                require(0 <= bh <= eh <= e and bh <= bt <= et and eh <= et, key)
                require(vh > 0 and eh > 0 and at - ah <= vt - vh and bt - bh <= et - eh, key)
                ref = vt, et, at, bt
                require(truth.setdefault(key[1], ref) == ref, key)
                scores[key] = (vt - vh, et - eh, at - ah, bt - bh, at, bt)
    require(metadata is not None, path)
    require(set(times) == set(product(MODES, range(1, repeats + 1), STEPS)), ("missing timings", path))
    want = product(MODES, product((0, n // 2 + 1, n - 1), (6, 17, 24, 29)))
    require(set(scores) == set(want), ("missing CPU samples", path))
    return times, scores


def summarize(path, n, repeats):
    times, scores = read_run(path, n, repeats)
    rows = []
    for metrics in quality(scores, MODES):
        mode = metrics["mode"]
        rollouts = []
        for r in range(1, repeats + 1):
            steps = [times[mode, r, t] for t in STEPS]
            warm, cycle = steps[0][4:6]
            require(all(x[4:6] == (warm, cycle) for x in steps), (mode, r))
            require(cycle + .1 >= warm + sum(x[0] + x[3] for x in steps), (mode, r))
            rollouts.append(dict(wall_us=mean(x[3] for x in steps) / n,
                                 submit_us=mean(x[1] for x in steps) / n,
                                 event_us=mean(x[2] for x in steps) / n,
                                 final_wait_us=mean(x[6] for x in steps) / n,
                                 scheduled_us=mean(x[3] for x in steps[::2]) / n,
                                 other_us=mean(x[3] for x in steps[1::2]) / n,
                                 cycle_ms=cycle / 1000))
        limits = {f"wall_us_{name}": fn(z["wall_us"] for z in rollouts)
                  for name, fn in (("min", min), ("max", max))}
        rows.append(dict(**metrics, **limits, **{k: median(z[k] for z in rollouts) for k in rollouts[0]}))
    ref = next(x for x in rows if x["mode"] == "graph")
    for row in rows:
        for name in ("wall_us", "cycle_ms"):
            row[name + "_vs_graph_pct"] = 100 * (row[name] / ref[name] - 1)
    return rows


def check_regressions(rows):
    regressions = [row for row in rows if row["critical_lost"]]
    require(not regressions, ("additional critical misses vs direct", regressions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    root = opts.folder
    checks, summary = [], []
    for side, length in ([(16, 24)] if opts.smoke else [(16, 130), (32, 130), (64, 24)]):
        for row in check_audit(root / f"check-{side}.csv", length):
            checks.append(dict(vertices=2 * side * side, **row))
    for side, n in ([(32, 64)] if opts.smoke else product((32, 64), (64, 1024))):
        for row in summarize(root / f"run-{side}-{n}.csv", n, 2 if opts.smoke else 4):
            summary.append(dict(vertices=2 * side * side, worlds=n, **row))
    save(root / "audit.csv", checks)
    save(root / "summary.csv", summary)
    check_regressions(checks + summary)


if __name__ == "__main__":
    main()
