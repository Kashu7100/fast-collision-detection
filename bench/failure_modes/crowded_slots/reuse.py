#!/usr/bin/env python3
"""Why Meshlet lists nothing from the other sheet even at K=8: replay the recorded positions (see README.md).

    python bench/failure_modes/crowded_slots/reuse.py .build/crowded-slots-out/trace/bvh8k4.npz

Takes the vertices that cross between searches 6 and 7 of the reference run and feeds the recorded positions
of searches 0 to 6, which every arm shares, to fresh detectors: in order (as in the closed loop), once cold at
search 6, and in order with fcd_reset just before search 4, 5 or 6. Reports how many of those vertices have an
entry from the other sheet at search 6.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kdet  # noqa: E402
import verify  # noqa: E402

ARMS = (("meshlet", 8), ("meshlet-high", 8), ("meshlet-spatial", 8), ("bvh8", 8))
LAST = 6  # the last search before the crossing


def main():
    rec = np.load(sys.argv[1])
    q, tris, layer = rec["q"], rec["tris"], int(rec["nv_layer"])
    radius = 0.0075
    crossing = np.array(sorted({v for v, _, _ in verify.swept(q[LAST], q[LAST + 1], tris, None, layer, ee=False)["vt"]}))

    def listed(name, k, searches, reset_at=None):
        det = kdet.make(name, k, q[0], tris, radius)
        for s in searches:
            if s == reset_at:
                det.reset()
            vt, _, _ = det.detect(q[s], radius)
        other = vt[(vt[:, 0] >= layer) != (tris[vt[:, 1], 0] >= layer), 0]
        return int(np.isin(crossing, other).sum())

    print(f"Vertices crossing between searches {LAST} and {LAST + 1}: {len(crossing)}. "
          f"How many list the other sheet at search {LAST}:\n")
    print("| Detector | In order, 0 to 6 | Cold at 6 | Reset before 4 | Reset before 5 | Reset before 6 |")
    print("|---|---:|---:|---:|---:|---:|")
    order = range(LAST + 1)
    for name, k in ARMS:
        cells = [listed(name, k, order), listed(name, k, [LAST])] + [listed(name, k, order, s) for s in (4, 5, 6)]
        print(f"| {name}:{k} | " + " | ".join(str(c) for c in cells) + " |", flush=True)


if __name__ == "__main__":
    main()
