"""Warp port of the two diagnostic controls in bench/failure_modes/meshlet_closing_fold.

These prescribed inputs are separate from Suite v3. See Scene.swift and the
original CPU rank and normal-release derivations in that directory.
"""

import csv
import sys

import numpy as np
import warp as wp
from bvh8_warp import WarpBVH8CollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector

R = np.float32(0.0075)
GAPS = {
    "cold-022": [1.04] * 4 + [0.60, 0.16, -0.28],
    "cold-024": [1.04] * 4 + [0.56, 0.08, -0.40],
    "return-022": [0.60] * 6 + [1.04, 0.60, 0.16, -0.28],
}


def patches(gap):
    z = R * np.float32(gap) / 2
    return np.array(
        [
            [0, 0, -z],
            [0.008, 0, -z],
            [0, 0.008, -z],
            [0.001, 0.001, z],
            [0.006, 0.001, z],
            [0.001, 0.006, z],
        ],
        np.float32,
    )


def grid():
    positions, faces = [], []
    for y in range(7):
        for x in range(7):
            positions.append(
                [(x - 3) * np.float32(0.0031), (y - 3) * np.float32(0.0026), 0]
            )
            if x < 6 and y < 6:
                a = 7 * y + x
                faces.extend([[a, a + 1, a + 7], [a + 1, a + 8, a + 7]])
    positions.extend(
        [[-0.001, -0.001, 0.004], [0, 0.001, 0.004], [0.001, -0.001, 0.004]]
    )
    faces.append([49, 50, 51])
    return np.array(positions, np.float32), np.array(faces, np.int32)


def detector(mode, x, f, k):
    if mode == "bvh8":
        return WarpBVH8CollisionDetector(x, f, R, top_k=k)
    return WarpMeshletCollisionDetector(
        x,
        f,
        R,
        top_k=k,
        stride=1 if mode == "stride1" else 6,
        high_recall=mode == "high",
        spatial_discovery=mode == "spatial",
    )


def pairs(a):
    return set(map(tuple, a.tolist()))


def run(writer, mode, k):
    for name, gaps in GAPS.items():
        d = detector(
            mode, patches(gaps[0]), np.array([[0, 1, 2], [3, 5, 4]], np.int32), k
        )
        vt_ref = {(v, 1 - v // 3) for v in range(6)}
        ee_ref = {(a, b) for a in range(3) for b in range(3, 6)}
        history = []
        for j, gap in enumerate(gaps):
            vt, ee = map(pairs, d.detect(patches(gap)))
            history.append((vt, ee))
            wvt, wee = (set.union(*s) for s in zip(*history[-3:]))
            # Only upper-vertex/lower-face rows supply this one-dimensional impulse.
            release = ""
            if j == len(gaps) - 2:
                free = 1000 * R * (2 * gap - gaps[j - 1])
                release = (
                    f"{max(free, 0.15) if vt & {(3, 0), (4, 0), (5, 0)} else free:.2f}"
                )
            inside = abs(gap) < 1
            writer.writerow(
                [
                    mode,
                    k,
                    name,
                    j,
                    gap,
                    len(vt & vt_ref),
                    len(ee & ee_ref),
                    len(wvt & vt_ref) if inside else 0,
                    len(wee & ee_ref) if inside else 0,
                    release,
                    "",
                    "" if mode == "bvh8" else int(d.state.numpy()[2]),
                ]
            )
    x, f = grid()
    vt, _ = detector(mode, x, f, k).detect(x)
    ids = sorted(int(t) for v, t in vt if v == 24)
    writer.writerow(
        [mode, k, "grid", 0, "", "", "", "", "", "", " ".join(map(str, ids)), ""]
    )


if __name__ == "__main__":
    wp.init()
    with open(sys.argv[1], "x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "mode",
                "k",
                "case",
                "step",
                "gap_r",
                "vt",
                "ee",
                "window_vt",
                "window_ee",
                "released_mm",
                "vertex24_faces",
                "refresh_flag",
            ]
        )
        for width in (4, 8):
            for method in ("default", "stride1", "high", "spatial", "bvh8"):
                run(writer, method, width)
