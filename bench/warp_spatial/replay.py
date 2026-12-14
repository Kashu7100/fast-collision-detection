"""Replay the original three-way timing schedule on a CUDA GPU."""

import hashlib
import json
import random
import statistics as st
import sys
from pathlib import Path

import full10
import meshlet_knn_warp as m
from bench_warp import (
    ReferenceSuite,
    WarpBVH8CollisionDetector,
    check_pairs,
    np,
    pair_keys,
    wp,
)

if not __debug__:
    raise RuntimeError("Enable Python assertions for trajectory checks")
wp.init()
suite = ReferenceSuite()
scene = suite.scene


def setup(obj, frames, skip):
    for frame in frames:
        obj.encode(frame)
    wp.synchronize()
    obj.reset()
    with wp.ScopedCapture() as warm:
        for frame in frames[:skip]:
            obj.encode(frame)
    with wp.ScopedCapture() as graph:
        for frame in frames[skip:]:
            obj.encode(frame)
    for _ in range(5):
        obj.reset()
        wp.capture_launch(warm.graph)
        wp.capture_launch(graph.graph)
    wp.synchronize()
    a = wp.Event(enable_timing=True)
    b = wp.Event(enable_timing=True)

    def sample():
        times = []
        for _ in range(3):
            obj.reset()
            wp.capture_launch(warm.graph)
            wp.record_event(a)
            wp.capture_launch(graph.graph)
            wp.record_event(b)
            wp.synchronize()
            times.append(wp.get_event_elapsed_time(a, b) / (len(frames) - skip))
        return times

    return sample


def make(t, x, f, r, k):
    if t == "V":
        return WarpBVH8CollisionDetector(x, f, r, top_k=k)
    module = full10 if t == "L" else m
    return module.WarpMeshletCollisionDetector(x, f, r, top_k=k, spatial_discovery=True)


def ordered(d):
    return [pair_keys(p[np.argsort(p[:, 0], kind="stable")]) for p in d.pairs()]


def check(i, k, tags, steps, out, seed):
    name, x, f, r, frames, _ = scene(i)
    gpu = [wp.array(y, dtype=wp.vec3, device="cuda") for y in frames]
    ds = {t: make(t, x, f, r, k) for t in tags}
    a = ds["L"]
    for j, y in enumerate(gpu):
        a.encode(y)
        expected = ordered(a)
        for t, d in ds.items():
            if t in ("L", "V"):
                continue
            d.encode(y)
            for what in (
                "vt_prev",
                "ee_prev",
                "ee_rev",
                "state",
                "prev_disc_pos",
                "last_radius",
            ):
                assert np.array_equal(
                    getattr(a, what).numpy(), getattr(d, what).numpy()
                ), (i, k, j, t, what)
            assert all(np.array_equal(z, q) for z, q in zip(ordered(d), expected)), (
                i,
                j,
                t,
                "order",
            )
            if t == "final":
                assert not check_pairs(*d.pairs(), f, d.edges, len(x), k)
    for d in ds.values():
        d.reset()
    print("match", i, k, name, len(frames), a.virt_count, flush=True)
    timers = {t: setup(o, gpu, 5) for t, o in ds.items()}
    rng = random.Random(seed + i + k)
    vals = {t: [] for t in ds}
    for j in range(steps):
        if j % 2 == 0:
            order = list(ds)
            rng.shuffle(order)
        else:
            order = order[::-1]
        samples = {t: timers[t]() for t in order}
        for t, v in samples.items():
            vals[t].append(st.median(v))
        print(
            json.dumps(
                {
                    "name": name,
                    "k": k,
                    "i": i,
                    "j": j,
                    "samples": samples,
                    "matched": len(frames),
                }
            ),
            file=out,
            flush=True,
        )
    print(
        "us",
        i,
        k,
        name,
        {t: round(1000 * st.mean(v), 3) for t, v in vals.items()},
        flush=True,
    )


if __name__ == "__main__":
    for mod, expected in [
        (m, "1cec862c80eb418122a92e72420cf683d25d58dbcace6581a54eabe37234a449"),
        (full10, "9e5550d4d470b0c1824eb55accbf850de12c4a9dc6f8825cea5de222eceb2c65"),
    ]:
        assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() == expected
    with open(sys.argv[1], "x") as out:
        for k in (8, 4):
            for i in [7, 2, 12, 8, 6, 0, 1, 3, 9, 11, 10, 4, 5]:
                check(i, k, ["L", "final", "V"], 20, out, 11256)
