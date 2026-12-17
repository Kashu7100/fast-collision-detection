"""CUDA-only, opt-in fourth VT experiment for the two-sheet drop in #160.

Run with --verify to check every edited list against an exhaustive GPU search.
The helper is a separate shared library. No changes to the detector or solver.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import warp as wp

from fourth_metrics import boundary_vertices, exterior_coverage, sweep_counts, topology

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "closed_loop"))
import closed_loop as cl  # noqa: E402
import fast_collision  # noqa: E402


def face_order(rest, faces):
    """Split by widest rest axis, keeping 256-face roots and eight-face leaves intact."""
    centers = rest[faces].mean(axis=1)
    ids = np.arange(len(faces), dtype=np.int32)

    def split(group):
        if len(group) <= 8:
            return
        pts = centers[group]
        axis = np.ptp(pts, axis=0).argmax()
        # CUDA refits 32 leaves per root. Avoid joining unrelated subtrees
        # in the same root when the number of faces is not a power of two.
        grain = 256 if len(group) > 256 else 8
        mid = grain * ((len(group) + grain - 1) // (2 * grain))
        group[:] = group[np.argpartition(pts[:, axis], mid)]
        split(group[:mid])
        split(group[mid:])

    split(ids)
    return np.column_stack((faces[ids], ids)).astype(np.int32)


class Fourth:
    """One scratch allocation per simulation. Install only on contiguous K=4 CUDA Hash output."""

    def __init__(self, library, swapped, rest, faces, boundary=False):
        self.sw = swapped
        n, nf = len(rest), len(faces)
        if swapped.det.max_vt_pairs != 4 * n or swapped.det.max_ee_pairs != 4 * len(swapped.det.edges):
            raise ValueError("Build the detector with four slots for VT and EE")
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.kernel = self.lib.crowded_fourth_boundary if boundary else self.lib.crowded_fourth
        ptr, integer = ct.c_void_p, ct.c_int
        args = [ptr] * 5 + [integer] * 3 + [ct.c_float] + [ptr] * 6 + [integer, ptr]
        self.kernel.argtypes = args + ([ptr] if boundary else [])
        self.kernel.restype = integer

        def upload(a):
            dtype = wp.float32 if a.dtype == np.float32 else wp.int32
            return wp.array(np.ascontiguousarray(a).ravel(), dtype=dtype, device=swapped.device)

        labels, adj = topology(swapped.det.edges, n)
        self.geom = [upload(a) for a in (rest, faces, labels, adj)]
        self.boundary = boundary_vertices(faces, n) if boundary else None
        self.flags = upload(self.boundary) if boundary else None
        self.dims = (n, nf, adj.shape[1], swapped.radius)
        self.ordered = upload(face_order(rest, faces))
        # Each 256-face root has 32 leaves, each box holds six floats.
        self.boxes = wp.empty(6 * 33 * ((nf + 255) // 256), dtype=wp.float32, device=swapped.device)
        self.hints = upload(np.full(n, -1, dtype=np.int32))

    def apply(self, q, ids, exhaustive=False):
        s = self.sw
        rest, faces, labels, adj = self.geom
        extra = (self.flags.ptr,) if self.flags is not None else ()
        rc = self.kernel(rest.ptr, q.ptr, faces.ptr, labels.ptr, adj.ptr, *self.dims,
                         s.counters.ptr, s.vt[0].ptr, ids.ptr, self.ordered.ptr,
                         self.boxes.ptr, self.hints.ptr, exhaustive, wp.get_stream(s.device).cuda_stream, *extra)
        if rc:
            raise RuntimeError(f"fourth-slot CUDA error {rc}")


def trial(opt, library, verify, sweeps, coverage_search=6, boundary=False):
    from crowded_slots import Drop

    cl.SCENES["drop"] = lambda: Drop(opt)
    sim = cl.Simulation("drop", "st-knn", opt)
    s = sim.swapped
    rest = sim.model.particle_q.numpy().copy()
    faces = sim.model.tri_indices.numpy().reshape(-1, 3).astype(np.int32)
    edges = s.det.edges
    method = Fourth(library, s, rest, faces, boundary=boundary) if library else None
    reference = wp.empty_like(s.vt[1]) if verify and method else None
    base = s.search
    counts, changes, history, frames, drops = [], [], [], [], []
    sample = None

    def search(q):
        nonlocal sample
        base(q)
        nv, ne = map(int, s.counters.numpy())
        if not (0 <= nv <= 4 * len(rest) and 0 <= ne <= 4 * len(edges)):
            raise ValueError("output exceeds K=4")
        counts.append((nv, ne))
        if sweeps:
            history.append(q.numpy().copy())
        before = None
        if method:
            if reference is not None:
                wp.copy(reference, s.vt[1])
                method.apply(q, reference, exhaustive=True)
            before = s.vt[1].numpy()[:nv].copy()
            method.apply(q, s.vt[1])
            ids = s.vt[1].numpy()[:nv]
            if reference is not None:
                np.testing.assert_array_equal(ids, reference.numpy()[:nv])
            owner = s.vt[0].numpy()[:nv]
            diff = np.flatnonzero(before != ids)
            sizes = np.bincount(owner)
            changed = owner[diff]
            if np.any(sizes[changed] != 4) or np.unique(changed).size != len(diff):
                raise ValueError("expected at most one edit per full row")
            last = np.r_[owner[:-1] != owner[1:], True]
            earlier = changed[~last[diff]]
            if earlier.size and (not boundary or not method.boundary[earlier].all()):
                raise ValueError("unexpected edit outside the fourth slot")
            if sizes.max(initial=0) > 4 or np.unique(owner.astype(np.int64) * len(faces) + ids).size != nv:
                raise ValueError("overfull or duplicate VT row")
            changes.append(len(diff))
        if len(counts) - 1 == coverage_search:
            # Snapshot just this query. The next search reuses the same output buffers.
            sample = (q.numpy().copy(), s.vt[0].numpy()[:nv].copy(), s.vt[1].numpy()[:nv].copy(), before)

    s.search = search
    detect = sim.solver._collision_detection_penetration_free

    def counted(state, **kwargs):
        detect(state, **kwargs)
        drops.append(cl.dropped_contacts(sim.solver.trimesh_collision_info))

    sim.solver._collision_detection_penetration_free = counted
    measure = cl.PenetrationCounter(sim.model)
    try:
        for _ in range(opt.frames):
            sim.frame()
            frames.append(int(measure(sim.state.particle_q)))
    finally:
        s.search = base
        sim.solver._collision_detection_penetration_free = detect
        s.det.close()
    if len(counts) != 60 or len(drops) != len(counts) or sample is None:
        raise ValueError("unexpected schedule")
    q, owners, targets, before = sample
    coverage = exterior_coverage(q, rest, faces, edges, s.radius, owners, targets, before)
    name = "boundary" if boundary else "fourth"
    if not method:
        name = "stock"
    result = dict(method=name, turn=opt.turn, h=opt.h,
                  exterior=dict(search=coverage_search, **coverage),
                  crossings=frames, peak=max(frames), searches=len(counts), dropped=int(sum(drops)),
                  first_frame=next((i for i, c in enumerate(frames) if c), None),
                  max_vt=max(v for v, _ in counts), max_ee=max(e for _, e in counts),
                  replacements=sum(changes), exhaustive_checks=len(changes) if verify else 0)
    if sweeps:
        result.update(sweep_counts(history, sim.state.particle_q.numpy(), faces, edges, len(rest) // 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="path to the separately built fourth-slot library")
    parser.add_argument("--turn", type=float, default=7.0)
    parser.add_argument("--h", type=float, default=0.0026)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--boundary", action="store_true",
                        help="compare fourth with recovery of a sole exterior contact on full boundary rows")
    parser.add_argument("--sweeps", action="store_true", help="sweep between searches and through the final state")
    parser.add_argument("--coverage-search", type=int, default=6, choices=range(60), metavar="0-59",
                        help="zero-based search for the CPU exterior coverage check (default 6)")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    # Load CUDA before importing the existing scene, whose Metal harness overrides library discovery.
    fast_collision._get_lib()
    opt = SimpleNamespace(mesh="equilateral", n=30, h=args.h, gap0=0.012, v0=3.0, turn=args.turn,
                          gap=0.0055, frames=3, rows=128, device="cuda:0", per_iteration=False,
                          rounds=1, size=None)
    pair = [(args.library, False), (args.library, True)] if args.boundary else [(None, False), (args.library, False)]
    for i in range(args.repeats):
        for lib, recover in pair[::-1] if i % 2 else pair:
            result = trial(opt, lib, args.verify, args.sweeps, args.coverage_search, recover)
            print(json.dumps(dict(repeat=i + 1, **result)), flush=True)


if __name__ == "__main__":
    main()
