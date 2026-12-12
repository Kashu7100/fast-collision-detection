#!/usr/bin/env python3
"""Scores a run recorded with crowded_slots.py --record against the frozen oracle, one row per search.

    c++ -std=c++17 -O2 -ffp-contract=off -Iinclude -Icore/include -Icore/src \\
        bench/failure_modes/crowded_slots/score.cpp core/src/collision_mesh.cpp -o .build/crowded-slots/score
    python bench/failure_modes/crowded_slots/score.py .build/crowded-slots-out/trace/bvh8k4.npz > bvh8k4.csv
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def export(npz, path):
    d = np.load(npz)
    q, tris = d["q"], d["tris"].astype(np.uint32)
    ns, nv = q.shape[:2]
    edges = d["det_edges"].astype(np.uint32)
    vt_off = np.r_[0, np.cumsum(d["vt_n"])]
    ee_off = np.r_[0, np.cumsum(d["ee_n"])]
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", nv, len(tris), int(d["nv_layer"]), ns))
        f.write(tris.tobytes())
        f.write(struct.pack("<I", len(edges)))
        f.write(edges.tobytes())
        for s in range(ns):
            f.write(q[s].astype(np.float32).tobytes())
            for flat, off in ((d["vt"], vt_off), (d["ee"], ee_off)):
                part = flat[off[s]:off[s + 1]].astype(np.uint32)
                f.write(struct.pack("<I", len(part)))
                f.write(part.tobytes())


def main():
    npz, radius = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "0.0075"
    exe = ROOT / ".build/crowded-slots/score"
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        export(npz, tmp.name)
        sys.stdout.write(subprocess.run([str(exe), tmp.name, radius], check=True, capture_output=True, text=True).stdout)


if __name__ == "__main__":
    main()
