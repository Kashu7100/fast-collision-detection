"""Validate per-world resets and compare eager calls with single-step graph replay."""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, median

from analyze_worlds import require, save

PATHS = ("direct", "device", "replay")
MODES = ("lock", "device", "replay", "device_reset", "replay_reset")
AUDIT = ("rotation,step,world,kind,reset,age,hash_step,mode,vt,ee,vt_miss,ee_miss,"
         "crit_vt,crit_ee,vt_slots,ee_slots,missing_920_3833,top_vt,top_ee").split(",")
TIMING = "mode,rep,step,resets,submit_us,wall_us".split(",")


def masked(k, t):
    if t in (0, 23):
        return True
    if k == 2:
        return t % 7 in (1, 2)
    if k == 9:
        return t % 6 == 0
    return k >= 3 and (t + 2 * k) % (k + 2) == 0


def read(path, header):
    with path.open() as f:
        reader = csv.reader(f)
        require(next(reader, None) == header, path)
        for row in reader:
            require(len(row) == len(header), (path, reader.line_num))
            yield row


def audit(path, side, length):
    data = {}
    for row in read(path, AUDIT):
        mode = row.pop(7)
        r, t, w, k, reset, age, last, *scores = map(int, row)
        key = (r, t, w, mode)
        require(key not in data and k == (w + r) % 11, key)
        require(reset == masked(k, t) and 0 <= last <= age <= t, key)
        require(age % 2 or last == age, key)
        v, e, vm, em, a, b, c, d, known, tv, te = scores
        require(min(scores) >= 0 and a <= min(vm, c) and b <= min(em, d), key)
        require(c - a <= v and d - b <= e and (k != 0 or not any(scores)), key)
        require(vm <= tv and em <= te and tv - vm <= v and te - em <= e, key)
        require(c <= tv and d <= te, key)
        if bool(tv) != bool(v) or bool(te) != bool(e):
            require((side, t, k, age, tv, te) == (16, 126, 1, 103, 6, 10), (key, "unexpected emptiness"))
        if side == 32 and k == 9:
            require(not b and a == known <= 1 and (not known or age == 0), key)
        else:
            require(not known, key)
        data[key] = (age, last, *scores)
    require(set(data) == set(product((0, 3), range(length), range(11), PATHS)), path)
    totals = {m: dict(vertices=2 * side * side, mode=m, samples=0, resets=0,
                      odd_resets=0, even_resets=0, consecutive=0, critical_vt=0, critical_ee=0,
                      known_miss=0, oracle_empty_disagreements=0, critical_slots=0, topk_lost=0, topk_gained=0) for m in PATHS}
    for r, w in product((0, 3), range(11)):
        k = (r + w) % 11
        next_age = 0
        for t in range(length):
            reset = masked(k, t)
            age = 0 if reset else next_age
            ref = data[r, t, w, "direct"]
            for m in PATHS:
                z = data[r, t, w, m]
                require(z[0] == age and z[:2] == ref[:2], (r, t, w, m, "phase"))
                require(z[11:] == ref[11:] and z[8:10] == ref[8:10], (r, t, w, m, "oracle"))
                require(z[6] <= ref[6] and z[7] <= ref[7], (r, t, w, m, "critical regression"))
                require(all(bool(z[j]) == bool(ref[j]) for j in (2, 3)), (r, t, w, m, "emptiness"))
                count = totals[m]
                count["oracle_empty_disagreements"] += int(bool(z[2]) != bool(z[11]) or bool(z[3]) != bool(z[12]))
                count["samples"] += 1
                count["resets"] += reset
                count["consecutive"] += int(t > 0 and reset and next_age == 1)
                if t and reset:
                    count["odd_resets" if next_age % 2 else "even_resets"] += 1
                count["critical_vt"] += z[6]
                count["critical_ee"] += z[7]
                count["known_miss"] += z[10]
                count["critical_slots"] += z[8] + z[9]
                for col in (4, 5):
                    count["topk_lost"] += max(0, z[col] - ref[col])
                    count["topk_gained"] += max(0, ref[col] - z[col])
            next_age = age + 1
    return list(totals.values())


def timing(path, worlds):
    data = {}
    for m, rep, t, resets, host, wall in read(path, TIMING):
        key = m, int(rep), int(t)
        require(key not in data and int(resets) == (worlds // 16 if m.endswith("_reset") else 0), key)
        submit, elapsed = float(host), float(wall)
        require(0 < submit <= elapsed and math.isfinite(elapsed), key)
        data[key] = submit, elapsed
    reps, steps = range(1, 5), range(6, 30)
    require(set(data) == set(product(MODES, reps, steps)), path)
    rows = []
    for m in MODES:
        a = [mean(data[m, r, t][0] for t in steps) for r in reps]
        b = [mean(data[m, r, t][1] for t in steps) / worlds for r in reps]
        rows.append(dict(worlds=worlds, mode=m, host_batch_us=median(a), wall_us=median(b),
                         min_us=min(b), max_us=max(b)))
    by_mode = {x["mode"]: x["wall_us"] for x in rows}
    for z in rows:
        baseline = {"device": "lock", "replay": "lock", "replay_reset": "device_reset"}.get(z["mode"])
        z["reference"] = baseline or ""
        z["change_pct"] = 100 * (z["wall_us"] / by_mode[baseline] - 1) if baseline else ""
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    d = args.folder
    checks, times = [], []
    for side, length in ((16, 130), (32, 48), (64, 12)):
        checks.extend(audit(d / f"audit-{side}.csv", side, length))
    for n in (64, 1024):
        times.extend(timing(d / f"time-{n}.csv", n))
    save(d / "checks.csv", checks)
    save(d / "timing.csv", times)


if __name__ == "__main__":
    main()
