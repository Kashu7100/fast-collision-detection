"""Fixed-input detector time on a freshly generated drop. Run on an otherwise idle GPU."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import warp as wp

from cuda_fourth import Fourth, cl, fast_collision


def benchmark(library, source, blocks, boundary=False):
    from crowded_slots import Drop

    opt = SimpleNamespace(mesh="equilateral", n=30, h=0.0026, gap0=0.012, v0=3.0, turn=7.0,
                          gap=0.0055, frames=3, rows=128, device="cuda:0", per_iteration=False,
                          rounds=1, size=None)
    cl.SCENES["drop"] = lambda: Drop(opt)
    sim = cl.Simulation("drop", "st-knn", opt)
    s = sim.swapped
    rest = sim.model.particle_q.numpy().copy()
    faces = sim.model.tri_indices.numpy().reshape(-1, 3).astype("int32")
    helpers = {"stock": None, "fourth": Fourth(library, s, rest, faces)}
    if boundary:
        helpers["boundary"] = Fourth(library, s, rest, faces, boundary=True)
    a, b = ("fourth", "boundary") if boundary else ("stock", "fourth")
    base = s.search
    inputs = []

    def record(q):
        inputs.append(wp.clone(q))
        base(q)
        if helpers[source]:
            helpers[source].apply(q, s.vt[1])

    def replay(helper):
        for q in inputs:
            base(q)
            if helper:
                helper.apply(q, s.vt[1])

    try:
        s.search = record
        for _ in range(opt.frames):
            sim.frame()
        s.search = base
        if len(inputs) != 60:
            raise ValueError("A graph must contain the entire 60-search stride-aligned drop")
        graphs = {}
        for arm in (a, b):
            replay(helpers[arm])
            wp.synchronize()
            with wp.ScopedCapture(device=s.device) as cap:
                replay(helpers[arm])
            graphs[arm] = cap.graph
        # The helpers edit only the returned VT list. Both graphs advance the
        # same detector through the same positions and leave Hash history intact.
        order = [a, b, b, a] * 8
        pairs = [(wp.Event(enable_timing=True), wp.Event(enable_timing=True)) for _ in order]
        for arm in order[:8]:
            wp.capture_launch(graphs[arm])
        for block in range(blocks):
            samples = {a: [] for a in graphs}
            for (start, end), arm in zip(pairs, order):
                wp.record_event(start)
                wp.capture_launch(graphs[arm])
                wp.record_event(end)
            wp.synchronize()
            for (start, end), arm in zip(pairs, order):
                samples[arm].append(wp.get_event_elapsed_time(start, end) * 1000 / len(inputs))
            print(json.dumps(dict(source=source, block=block, us_per_search=samples,
                                  medians={k: median(v) for k, v in samples.items()})), flush=True)
            order = order[1:] + order[:1]
    finally:
        s.search = base
        s.det.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--source", choices=["stock", "fourth"], default="stock")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--boundary", action="store_true", help="compare fourth with boundary on the same inputs")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    fast_collision._get_lib()
    benchmark(args.library, args.source, args.blocks, args.boundary)
