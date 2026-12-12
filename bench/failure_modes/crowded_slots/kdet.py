"""Metal detectors with a chosen slot count, through the copy built by build_k.sh."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
import fast_collision  # noqa: E402

LIB = ROOT / ".build/crowded-slots/.build/release/libFastCollisionC.dylib"
fast_collision._find_library = lambda: LIB  # the copy reads FCDK_* in fcd_create

# name -> (CollisionDetector keyword arguments, which slot variable the backend reads)
BACKENDS = {
    "bvh8": (dict(backend="bvh8"), "FCDK_BVH_TOPK"),
    "hash-s2": (dict(backend="st-knn", hash_stride=2), "FCDK_ST_TOPK"),
    "hash-s1": (dict(backend="st-knn", hash_stride=1), "FCDK_ST_TOPK"),
    "meshlet": (dict(backend="meshlet-knn"), "FCDK_ST_TOPK"),
    "meshlet-high": (dict(backend="meshlet-knn", meshlet_high_recall=True), "FCDK_ST_TOPK"),
    # The Metal grid hash also keeps the exact nearest four per query: a second exact Top-4, not an all-pairs list.
    "grid-hash": (dict(backend="grid-hash"), None),
}


def make(name, k, q, tris, radius, **extra):
    if not LIB.exists():
        raise FileNotFoundError(f"{LIB} is missing: run bash bench/failure_modes/crowded_slots/build_k.sh")
    kwargs, var = BACKENDS[name]
    for v in ("FCDK_ST_TOPK", "FCDK_BVH_TOPK"):
        os.environ.pop(v, None)
    if var:
        os.environ[var] = str(k)
    try:
        return fast_collision.CollisionDetector(q, tris, query_radius=radius, **kwargs, **extra)
    finally:
        if var:
            os.environ.pop(var, None)
