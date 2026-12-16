"""Small, deterministic tests for cuda_fourth.py. Takes the helper library path as argv[1]."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import warp as wp

from cuda_fourth import Fourth


def check(library):
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")

    # Six owners, four nearby faces, two exterior faces and one long one-ring neighbor.
    tri = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32) * 0.001
    rest = np.zeros((27, 3), dtype=np.float32)
    faces = np.arange(6, 27, dtype=np.int32).reshape(-1, 3)
    for k, f in enumerate(faces):
        rest[f] = tri
        rest[f, 2] = 0.001 * (k + 1) if k < 4 else 0.012
    edges = [(i, i + 1) for i in range(17)] + [(18, 19), (19, 20), (21, 22), (22, 23),
                                                (3, 24), (24, 25), (25, 26)]
    edges = np.asarray(edges, dtype=np.int32)
    rows = [[0], [2, 1], [0, 2, 3, 1], [0, 1, 2, 3], [1, 2, 3], [0, 4, 1, 2]]
    owners = np.repeat(np.arange(len(rows)), [len(x) for x in rows]).astype(np.int32)
    initial = np.concatenate(rows).astype(np.int32)

    def ints(a):
        return wp.array(a, dtype=wp.int32)

    sw = SimpleNamespace(det=SimpleNamespace(edges=edges, max_vt_pairs=4 * len(rest), max_ee_pairs=4 * len(edges)),
                         device=wp.get_device(), radius=0.0075, counters=ints([len(owners), 0]), vt=[ints(owners)])
    method = Fourth(library, sw, rest, faces)
    ids = ints(initial)
    # Slot indices 6 and 10 are the two unaligned full, rest-close rows.
    # Owner 3 alone has a one-ring edge to face 6, with the 2.4 mm crease exception.
    tests = [
        ((0.004, 0.004, 0.009), (4, 4)),  # lower id wins a tie
        ((0.006, 0.003, 0.009), (5, 5)),  # invalidate the warm bound
        ((0.006, 0.005, 0.003), (6, 5)),
        ((0.006, 0.005, 0.002), (6, 6)),
        ((0.0075, 0.009, 0.012), (1, 3)),  # strict radius
        ((0.012, 0.012, 0.012), (1, 3)),
        ((0.002, 0.003, 0.012), (4, 4)),
    ]
    for heights, answer in tests:
        pos = rest.copy()
        pos[faces[4:], 2] = np.array(heights, dtype=np.float32)[:, None]
        expected = initial.copy()
        expected[[6, 10]] = answer
        q = wp.array(pos, dtype=wp.vec3)
        for exhaustive in (False, True):
            ids.assign(initial)
            method.apply(q, ids, exhaustive)
            np.testing.assert_array_equal(ids.numpy(), expected)
    sw.counters.zero_()
    ids.assign(initial)
    method.apply(q, ids)
    np.testing.assert_array_equal(ids.numpy(), initial)
    print("Passed seven poses and empty input")


if __name__ == "__main__":
    # Unlike the full simulation, this standalone check never loads the detector,
    # which normally registers the shared CUDA runtime directory on Windows.
    if sys.platform == "win32" and os.environ.get("CUDA_PATH"):
        cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
        dll_dirs = [os.add_dll_directory(p) for p in (cuda_bin, cuda_bin / "x64") if p.is_dir()]
    check(sys.argv[1])
