"""Compare grouped replay against the same graph with an identity row table."""
import argparse
import math
from itertools import product
from pathlib import Path
from statistics import mean, median

from analyze_steps import read
from analyze_worlds import require, save

COLUMNS = "scene,worlds,pattern,grouped,rep,step,even,wall_us".split(",")
SCENES = ("shear", "fold")
PATTERNS = (0, 16, -16, 4, -4)
REPS = range(1, 5)
STEPS = range(6, 30)


def summarize(rows, n):
    data = {}
    for scene, worlds, pattern, grouped, rep, step, even, wall in rows:
        key = (scene, int(pattern), int(grouped), int(rep), int(step))
        even, wall = int(even), float(wall)
        require(key not in data and int(worlds) == n, key)
        require(0 <= even <= n and math.isfinite(wall) and wall > 0, key)
        if int(pattern) == 0:
            require(even == (0 if int(step) % 2 else n), key)
        data[key] = even, wall
    require(set(data) == set(product(SCENES, PATTERNS, (0, 1), REPS, STEPS)), "coverage")
    for scene, pattern in product(SCENES, PATTERNS):
        before, after = [], []
        for r in REPS:
            a, b = [[data[scene, pattern, g, r, t] for t in STEPS] for g in (0, 1)]
            require(all(x[0] == y[0] for x, y in zip(a, b)), "mismatched phase counts")
            before.append(mean(x[1] for x in a) / n)
            after.append(mean(x[1] for x in b) / n)
        gains = [100 * (1 - b / a) for a, b in zip(before, after)]
        yield dict(scene=scene, worlds=n, pattern=pattern, identity_us=median(before),
                   grouped_us=median(after), saved_pct=median(gains),
                   min_pct=min(gains), max_pct=max(gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    d = parser.parse_args().folder
    results = []
    for n in (64, 1024):
        results.extend(summarize(read(d / f"sweep-{n}.csv", COLUMNS), n))
    save(d / "sweep.csv", results)


if __name__ == "__main__":
    main()
