"""Metal detectors with a chosen slot count and opt-ins, through the copy built by build_k.sh."""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
import fast_collision  # noqa: E402

LIB = ROOT / ".build/crowded-slots/.build/release/libFastCollisionC.dylib"
fast_collision._find_library = lambda: LIB  # the copy reads FCDK_* in fcd_create

# name -> (CollisionDetector keyword arguments, which slot variable the backend reads, other FCDK_* settings)
BACKENDS = {
    "bvh8": (dict(backend="bvh8"), "FCDK_BVH_TOPK", {}),
    "hash-s2": (dict(backend="st-knn", hash_stride=2), "FCDK_ST_TOPK", {}),
    "hash-s1": (dict(backend="st-knn", hash_stride=1), "FCDK_ST_TOPK", {}),
    "meshlet": (dict(backend="meshlet-knn"), "FCDK_ST_TOPK", {}),
    "meshlet-high": (dict(backend="meshlet-knn", meshlet_high_recall=True), "FCDK_ST_TOPK", {}),
    # Opt-in direct edge discovery and earlier refresh under relative motion (#233, #241); implies high recall.
    "meshlet-spatial": (dict(backend="meshlet-knn", meshlet_high_recall=True), "FCDK_ST_TOPK",
                        {"FCDK_MESHLET_SPATIAL": "1"}),
    # The Metal grid hash also keeps the exact nearest four per query: a second exact Top-4, not an all-pairs list.
    "grid-hash": (dict(backend="grid-hash"), None, {}),
}
VARS = ("FCDK_ST_TOPK", "FCDK_BVH_TOPK", "FCDK_MESHLET_SPATIAL", "FCDK_BODY_FILTER", "FCDK_BODY_SPLIT")


@contextmanager
def settings(name, k, body_filter=None, split=None):
    """Set the FCDK_* variables for one fcd_create and yield the CollisionDetector arguments."""
    if not LIB.exists():
        raise FileNotFoundError(f"{LIB} is missing: run bash bench/failure_modes/crowded_slots/build_k.sh")
    kwargs, var, extra = BACKENDS[name]
    values = dict(extra)
    if var:
        values[var] = str(k)
    if body_filter:
        values |= {"FCDK_BODY_FILTER": str(body_filter), "FCDK_BODY_SPLIT": str(split)}
    for v in VARS:
        os.environ.pop(v, None)
    os.environ.update(values)
    try:
        yield kwargs
    finally:
        for v in VARS:
            os.environ.pop(v, None)


def make(name, k, q, tris, radius, **extra):
    with settings(name, k) as kwargs:
        return fast_collision.CollisionDetector(q, tris, query_radius=radius, **kwargs, **extra)


class Split:
    """Separate same-sheet and cross-sheet searches with k slots each (#180), outputs concatenated.

    Swift's SplitCollisionEngine runs one engine with CollisionBodyFilter.selfOnly and one with
    .externalOnly; this does the same through two library handles. Vertices [0, split) are sheet A.
    """

    def __init__(self, name, k, q, tris, radius, split, **extra):
        if name not in ("hash-s1", "hash-s2", "meshlet", "meshlet-high", "meshlet-spatial"):
            raise ValueError("the body filter exists for st-knn and meshlet-knn only")
        self.parts = []
        for body_filter in (1, 2):  # same body, other body
            with settings(name, k, body_filter, split) as kwargs:
                self.parts.append(fast_collision.CollisionDetector(q, tris, query_radius=radius, **kwargs, **extra))
        edges = [p.edges for p in self.parts]
        assert np.array_equal(*edges), "the two searches number edges differently"
        self.edges = edges[0]
        self.max_vt_pairs = sum(p.max_vt_pairs for p in self.parts)
        self.max_ee_pairs = sum(p.max_ee_pairs for p in self.parts)

    def detect(self, positions, query_radius=0.0, copy=True):
        res = [p.detect(positions, query_radius, copy) for p in self.parts]
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), sum(r[2] for r in res)

    def found_counts(self):
        (a_vt, a_ee), (b_vt, b_ee) = (p.found_counts() for p in self.parts)
        return a_vt + b_vt, a_ee + b_ee
