#!/usr/bin/env python3
"""A sheet dropped onto a sheet lying on the floor, in Newton VBD, with K chosen per detector (#160).

Uses the solver, materials, detector swap and penetration counter of bench/closed_loop/closed_loop.py
unchanged. Only the scene and the detector settings (K, split searches, Meshlet spatial discovery) differ.
See README.md.

    bash bench/failure_modes/crowded_slots/build_k.sh
    python bench/failure_modes/crowded_slots/crowded_slots.py --arm bvh8:4 bvh8:8 meshlet:4 split-hash-s2:4 newton
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "closed_loop"))
import kdet  # noqa: E402  (must load before closed_loop imports fast_collision's library)
import verify  # noqa: E402
import closed_loop as cl  # noqa: E402

import newton  # noqa: E402


def layer_mesh(kind, n, h):
    """closed_loop.sheet() with its spacing fixed to h: (positions, faces, columns)."""
    stretch = {"equilateral": math.sqrt(3) / 2}.get(kind, 1.0)
    nx = round(n * math.sqrt(stretch))
    return cl.sheet(kind, n, h * (nx - 1))


class Drop:
    """Sheet A lies on the floor; sheet B starts `gap0` above it, turned and shifted, moving down at v0."""

    gravity = -9.81

    def __init__(self, opt):
        self.opt = opt

    def build(self, builder, opt):
        builder.add_ground_plane()
        q, faces, _ = layer_mesh(opt.mesh, opt.n, opt.h)
        top = cl.MARGIN + 0.001  # A rests on the floor through Newton's 3 mm particle radius
        turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(opt.turn))
        for z, rot, vel, shift in (
            (top, wp.quat_identity(), 0.0, (0.0, 0.0)),
            (top + opt.gap0, turn, -opt.v0, (0.37 * opt.h, 0.21 * opt.h)),
        ):
            builder.add_cloth_mesh(
                pos=wp.vec3(shift[0], shift[1], z), rot=rot, scale=1.0,
                vertices=[wp.vec3(*map(float, p)) for p in q], indices=faces, vel=wp.vec3(0.0, 0.0, vel),
                density=0.2, tri_ke=1e3, tri_ka=1e3, tri_kd=2e-4, edge_ke=1e-3, edge_kd=1e-2, particle_radius=0.003,
            )  # fmt: skip
        self.nv = len(q)

    def ready(self, model, opt):
        pass

    def drive(self, states, dt):
        pass


class Recorder:
    """Keeps the positions and pair lists of every search, plus detector overflow."""

    def __init__(self, swapped):
        self.q, self.vt, self.ee, self.overflow = [], [], [], 0
        det, search = swapped.det, swapped.search

        def search_host(q):
            search(q)
            n_vt, n_ee = (int(x) for x in swapped.counters.numpy())
            found = det.found_counts()
            self.overflow += max(0, found[0] - n_vt) + max(0, found[1] - n_ee)
            self.q.append(q.numpy().copy())
            self.vt.append(np.stack([a.numpy()[:n_vt].copy() for a in swapped.vt], 1))
            self.ee.append(np.stack([a.numpy()[:n_ee].copy() for a in swapped.ee], 1))

        swapped.search = search_host  # closed_loop.SwappedDetector.detect calls self.search


class NativeRecorder:
    """Positions at each of Newton's own searches (pairs are not exported)."""

    def __init__(self, solver):
        self.q, self.vt, self.ee, self.overflow = [], None, None, 0
        detect = solver._collision_detection_penetration_free

        def wrapped(state, **kw):
            self.q.append(state.particle_q.numpy().copy())
            return detect(state, **kw)

        solver._collision_detection_penetration_free = wrapped


def run(arm, opt):
    name, _, k = arm.partition(":")
    k = int(k or 4)
    cl.SCENES["drop"] = lambda: Drop(opt)
    base = name.removeprefix("split-")
    if base in kdet.BACKENDS:
        # closed_loop.SwappedDetector builds its detector through cl.CollisionDetector: hand it one at this K.
        def factory(rest, faces, query_radius, **_):
            if name.startswith("split-"):  # sheet A's vertices come first
                return kdet.Split(base, k, rest, faces, query_radius, len(rest) // 2)
            return kdet.make(base, k, rest, faces, query_radius)

        cl.ARMS[arm], saved = dict(backend=base), cl.CollisionDetector
        cl.CollisionDetector = factory
        try:
            sim = cl.Simulation("drop", arm, opt)
        finally:
            cl.CollisionDetector = saved
        rec = Recorder(sim.swapped)
        caps = (sim.swapped.det.max_vt_pairs, sim.swapped.det.max_ee_pairs)
    else:
        sim = cl.Simulation("drop", name, opt)
        rec = NativeRecorder(sim.solver) if name.startswith("newton") else None
        caps = None
    count = cl.PenetrationCounter(sim.model)
    pens, dropped = [], [0]
    if name != "none":  # contacts that did not fit in the solver's rows, after every search (not only per frame)
        detect = sim.solver._collision_detection_penetration_free

        def counted(state, **kw):
            detect(state, **kw)
            dropped[0] += cl.dropped_contacts(sim.solver.trimesh_collision_info)

        sim.solver._collision_detection_penetration_free = counted
    for _ in range(opt.frames):
        sim.frame()
        pens.append(count(sim.state.particle_q))
    dropped = dropped[0]
    if isinstance(rec, Recorder) and not rec.q:
        raise RuntimeError("the recorder saw no search: closed_loop.SwappedDetector changed")
    res = dict(arm=arm, mesh=opt.mesh, n=opt.n, h=opt.h, v0=opt.v0, gap0=opt.gap0, turn=opt.turn, frames=opt.frames,
               radius=cl.MARGIN + opt.gap, first_frame=next((i for i, c in enumerate(pens) if c), None),
               worst=max(pens), final=pens[-1], dropped_rows=dropped, penetrations=pens,
               detector_overflow=rec.overflow if rec else None, capacity=caps)  # fmt: skip
    if rec is not None and rec.q:
        q = np.array(rec.q)
        step = np.linalg.norm(np.diff(q, axis=0), axis=2).max(1)
        # A sheet can pass completely through the other within one substep and leave no edge crossing a
        # triangle at the frame end, so also count vertices that swept through a triangle of the other sheet.
        layer, tris = len(q[0]) // 2, sim.model.tri_indices.numpy()
        swept = [len(verify.swept(q[s - 1], q[s], tris, None, layer, ee=False)["vt"]) for s in range(1, len(q))]
        res |= dict(searches=len(q), max_motion_per_search=float(step.max()), swept_vt=sum(swept),
                    first_swept_search=next((s + 1 for s, n in enumerate(swept) if n), None))  # fmt: skip
        if opt.record:
            out = opt.out / f"{opt.tag}{arm.replace(':', 'k')}.npz"
            extra = {}
            if rec.vt is not None:  # ragged lists, stored flat with per-search counts
                extra = dict(vt=np.concatenate(rec.vt), vt_n=[len(x) for x in rec.vt], ee=np.concatenate(rec.ee),
                             ee_n=[len(x) for x in rec.ee], det_edges=sim.swapped.det.edges)  # fmt: skip
            np.savez_compressed(out, q=q.astype(np.float32), tris=sim.model.tri_indices.numpy(),
                                edges=sim.model.edge_indices.numpy()[:, 2:4], nv_layer=len(q[0]) // 2, **extra)  # fmt: skip
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", nargs="+", default=["bvh8:4", "bvh8:8", "newton"],
                   help="detector[:K]: bvh8, hash-s2, hash-s1, meshlet, meshlet-high, meshlet-spatial, grid-hash; "
                        "split-<hash-s1|hash-s2|meshlet|meshlet-high|meshlet-spatial>:K for K same-sheet + K "
                        "other-sheet slots; or newton, none")
    p.add_argument("--mesh", default="equilateral", choices=["equilateral", "right"])
    p.add_argument("--n", type=int, default=30, help="vertices along a side (closed_loop.sheet)")
    p.add_argument("--h", type=float, default=0.0026, help="edge spacing [m]")
    p.add_argument("--v0", type=float, default=3.0, help="downward speed of the upper sheet at the start [m/s]")
    p.add_argument("--gap0", type=float, default=0.012, help="starting height of the upper sheet above the lower [m]")
    p.add_argument("--turn", type=float, default=7.0, help="rotation of the upper sheet about the vertical [deg]")
    p.add_argument("--gap", type=float, default=0.0055, help="search radius beyond the 2 mm contact distance [m]")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--record", action="store_true", help="save positions and pairs of every search")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path(".build/crowded-slots-out/runs"))
    opt = p.parse_args()
    opt.device, opt.per_iteration, opt.rounds, opt.size = "cpu", False, 1, None
    wp.config.quiet = True
    opt.out.mkdir(parents=True, exist_ok=True)
    for arm in opt.arm:
        res = run(arm, opt)
        with (opt.out / "results.jsonl").open("a") as f:
            f.write(json.dumps(res) + "\n")
        res.pop("penetrations")
        print(", ".join(f"{k} {v}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
