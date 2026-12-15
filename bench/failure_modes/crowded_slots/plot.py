#!/usr/bin/env python3
"""Draws crowded_slots.png from a --record phase sweep (see README.md).

    python bench/failure_modes/crowded_slots/plot.py .build/crowded-slots-out/phase
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLIND = 0.866 * 2.6  # [mm] the sixth in-plane tie of an h = 2.6 mm equilateral vertex
CAP = 0.5 * 0.85 * 7.5  # [mm] VBD's isotropic bound per search interval at r = 7.5 mm


def gaps(npz):
    d = np.load(npz)
    q, n = d["q"], int(d["nv_layer"])
    return (q[:, n:, 2].mean(1) - q[:, :n, 2].mean(1)) * 1e3  # mean height of sheet B above sheet A [mm]


def last_blind(g):
    """Height at the search just before the substep in which the sheets meet (height first below 1 mm)."""
    meet = next(i for i, x in enumerate(g) if x < 1.0)
    return g[meet - 1]


def main():
    out = Path(sys.argv[1])
    runs = {(r["tag"] if "tag" in r else "", r["arm"]): r for r in map(json.loads, open(out / "results.jsonl"))}
    rows = []
    for f in sorted(out.glob("*bvh8k*.npz")):
        tag, arm = f.stem.split("-bvh8k")
        rec = [r for r in map(json.loads, open(out / "results.jsonl")) if r["gap0"] == float(tag[1:]) and r["arm"] == f"bvh8:{arm}"][-1]
        rows.append((float(tag[1:]) * 1e3, int(arm), last_blind(gaps(f)), rec["swept_vt"] > 0 or rec["worst"] > 0, f))
    del runs

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)
    for k, style in ((4, dict(color="#c0392b", marker="o")), (8, dict(color="#2c7fb8", marker="s"))):
        f = next(r[4] for r in rows if r[1] == k and abs(r[0] - 12.0) < 1e-6)
        g = gaps(f)
        a.plot(np.arange(len(g)), g, lw=1.4, ms=4, label=f"exact BVH8, K={k}", **style)
    a.axhspan(BLIND, 7.5, color="#f4d03f", alpha=0.25, lw=0)
    a.text(4.6, 7.3, "interior vertices: Top-4 holds\nonly their own sheet", fontsize=8, va="top")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlim(-0.5, 12.5)
    a.set_ylim(-4.5, 13)
    a.set_xlabel("search (two per substep)")
    a.set_ylabel("mean height of B above A [mm]")
    a.set_title("Sheet B falls onto sheet A (start 12.0 mm)", fontsize=10)
    a.legend(fontsize=8, loc="lower left")

    for k, y, mk in ((4, 1, "o"), (8, 0, "s")):
        sel = [r for r in rows if r[1] == k]
        x = [r[2] for r in sel]
        crossed = [r[3] for r in sel]
        b.scatter([xi for xi, c in zip(x, crossed) if c], [y] * sum(crossed), marker=mk, color="#c0392b", s=40,
                  label="crossed" if k == 4 else None, zorder=3)  # fmt: skip
        b.scatter([xi for xi, c in zip(x, crossed) if not c], [y] * (len(x) - sum(crossed)), marker=mk,
                  facecolor="none", edgecolor="#555", s=40, label="no crossing" if k == 4 else None, zorder=3)  # fmt: skip
    b.axvspan(BLIND, CAP, color="#f4d03f", alpha=0.25, lw=0)
    b.axvline(CAP, color="#555", lw=0.8, ls="--")
    b.text(CAP + 0.04, 0.5, "VBD bound\n0.425 r", fontsize=8, va="center")
    b.text(BLIND - 0.04, 0.5, "0.866 h", fontsize=8, va="center", ha="right")
    b.set_yticks([0, 1], ["K=8", "K=4"])
    b.set_ylim(-0.6, 1.6)
    b.set_xlabel("height of B above A at the last search before they meet [mm]")
    b.set_title("Fourteen starting heights, 11.6 to 12.9 mm", fontsize=10)
    b.legend(fontsize=8, loc="upper right")
    fig.savefig(Path(__file__).with_name("crowded_slots.png"), dpi=150)


if __name__ == "__main__":
    main()
