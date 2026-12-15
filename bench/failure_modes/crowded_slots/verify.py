#!/usr/bin/env python3
"""Recomputes edge-triangle crossings from the recorded positions in float64, without Warp or the detectors.

    python bench/failure_modes/crowded_slots/verify.py .build/crowded-slots-out/trace/bvh8k4.npz

An edge crosses a triangle when its endpoints lie strictly on opposite sides of the triangle's plane and the
segment meets the plane strictly inside the triangle. Pairs sharing a vertex are skipped, as in closed_loop.py.
Prints, per search, the number of crossings, and for the first crossing the pair, which layer each side is on,
and the pair's distance at the previous search.
"""

import sys

import numpy as np


def crossings(q, edges, tris, chunk=4096):
    q = q.astype(np.float64)
    a, b, c = q[tris[:, 0]], q[tris[:, 1]], q[tris[:, 2]]
    tlo, thi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    n = np.cross(b - a, c - a)
    hits = []
    for s in range(0, len(edges), chunk):
        e = edges[s:s + chunk]
        p, r = q[e[:, 0]], q[e[:, 1]]
        lo, hi = np.minimum(p, r), np.maximum(p, r)
        ei, ti = np.nonzero(np.all((lo[:, None] <= thi[None]) & (tlo[None] <= hi[:, None]), axis=2))
        shared = np.any(e[ei][:, :, None] == tris[ti][:, None, :], axis=(1, 2))
        ei, ti = ei[~shared], ti[~shared]
        sp = np.einsum("ij,ij->i", n[ti], p[ei] - a[ti])
        sr = np.einsum("ij,ij->i", n[ti], r[ei] - a[ti])
        keep = sp * sr < 0
        ei, ti, sp, sr = ei[keep], ti[keep], sp[keep], sr[keep]
        x = p[ei] + (sp / (sp - sr))[:, None] * (r[ei] - p[ei])
        inside = np.ones(len(ei), bool)
        for u, v in ((a, b), (b, c), (c, a)):
            inside &= np.einsum("ij,ij->i", np.cross(v[ti] - u[ti], x - u[ti]), n[ti]) > 0
        hits += [(s + i, t) for i, t in zip(ei[inside], ti[inside])]
    return hits


def _orient(a, b, c, d):
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)


def _root(f, n, iters=60):
    """Bisection for a sign change of f(t) on [0, 1], vectorised over n pairs."""
    lo, hi = np.zeros(n), np.ones(n)
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        left = np.sign(fm) == np.sign(flo)
        lo, hi, flo = np.where(left, mid, lo), np.where(left, hi, mid), np.where(left, fm, flo)
    return 0.5 * (lo + hi)


def swept(q0, q1, tris, edges, layer, chunk=2048, ee=True):
    """Pairs between the two sheets whose coplanarity volume changes sign between two searches, with the contact
    inside the triangle (VT) or on both segments (EE) at the bisected root. Vertices move linearly in between, so a
    sheet that passes completely through the other is caught here even when no edge is left crossing at the end."""
    q0, q1 = q0.astype(np.float64), q1.astype(np.float64)
    at = lambda i, t: q0[i] + t[:, None] * (q1[i] - q0[i])  # noqa: E731
    lo = np.minimum(q0, q1)
    hi = np.maximum(q0, q1)
    out = {"vt": [], "ee": []}
    side = lambda v: v >= layer  # noqa: E731
    # VT: every vertex against every triangle of the other sheet
    tlo = np.minimum.reduce([lo[tris[:, k]] for k in range(3)])
    thi = np.maximum.reduce([hi[tris[:, k]] for k in range(3)])
    for s in range(0, len(q0), chunk):
        v = np.arange(s, min(s + chunk, len(q0)))
        vi, ti = np.nonzero(np.all((lo[v][:, None] <= thi[None]) & (tlo[None] <= hi[v][:, None]), axis=2))
        vi = v[vi]
        keep = side(vi) != side(tris[ti, 0])
        vi, ti = vi[keep], ti[keep]
        A, B, C = (tris[ti, k] for k in range(3))
        f = lambda t: _orient(at(A, t), at(B, t), at(C, t), at(vi, t))  # noqa: E731
        ch = np.sign(f(np.zeros(len(vi)))) * np.sign(f(np.ones(len(vi)))) < 0
        vi, ti, A, B, C = vi[ch], ti[ch], A[ch], B[ch], C[ch]
        if not len(vi):
            continue
        t = _root(f, len(vi))
        a, b, c, p = at(A, t), at(B, t), at(C, t), at(vi, t)
        n = np.cross(b - a, c - a)
        inside = np.ones(len(vi), bool)
        for u, w in ((a, b), (b, c), (c, a)):
            inside &= np.einsum("ij,ij->i", np.cross(w - u, p - u), n) > 0
        out["vt"] += list(zip(vi[inside].tolist(), ti[inside].tolist(), t[inside].tolist()))
    if not ee:
        return out
    # EE: every edge against every edge of the other sheet
    elo, ehi = np.minimum(lo[edges[:, 0]], lo[edges[:, 1]]), np.maximum(hi[edges[:, 0]], hi[edges[:, 1]])
    for s in range(0, len(edges), chunk):
        e = np.arange(s, min(s + chunk, len(edges)))
        ei, oi = np.nonzero(np.all((elo[e][:, None] <= ehi[None]) & (elo[None] <= ehi[e][:, None]), axis=2))
        ei = e[ei]
        keep = (side(edges[ei, 0]) != side(edges[oi, 0])) & (ei < oi)
        ei, oi = ei[keep], oi[keep]
        P, R, U, W = edges[ei, 0], edges[ei, 1], edges[oi, 0], edges[oi, 1]
        f = lambda t: _orient(at(P, t), at(R, t), at(U, t), at(W, t))  # noqa: E731
        ch = np.sign(f(np.zeros(len(ei)))) * np.sign(f(np.ones(len(ei)))) < 0
        ei, oi, P, R, U, W = ei[ch], oi[ch], P[ch], R[ch], U[ch], W[ch]
        if not len(ei):
            continue
        t = _root(f, len(ei))
        p, r, u, w = at(P, t), at(R, t), at(U, t), at(W, t)
        d1, d2, m = r - p, w - u, np.cross(r - p, w - u)
        mm = np.einsum("ij,ij->i", m, m)
        a_ = np.einsum("ij,ij->i", np.cross(u - p, d2), m) / mm
        b_ = np.einsum("ij,ij->i", np.cross(u - p, d1), m) / mm
        ok = (mm > 0) & (a_ > 0) & (a_ < 1) & (b_ > 0) & (b_ < 1)
        out["ee"] += list(zip(ei[ok].tolist(), oi[ok].tolist(), t[ok].tolist()))
    return out


def seg_tri_distance(q, e, t):
    """Smallest distance between a segment and a triangle (endpoints to triangle, edges to segment)."""
    from itertools import product

    q = q.astype(np.float64)
    P, R = q[e[0]], q[e[1]]
    A, B, C = q[t[0]], q[t[1]], q[t[2]]

    def pt_seg(x, u, v):
        d = v - u
        k = np.clip((x - u) @ d / (d @ d), 0, 1)
        return np.linalg.norm(x - u - k * d)

    def pt_tri(x):
        n = np.cross(B - A, C - A)
        n /= np.linalg.norm(n)
        y = x - (x - A) @ n * n
        if all(np.cross(v - u, y - u) @ n >= 0 for u, v in ((A, B), (B, C), (C, A))):
            return abs((x - A) @ n)
        return min(pt_seg(x, u, v) for u, v in ((A, B), (B, C), (C, A)))

    def seg_seg(p0, p1, q0, q1):
        best = min(pt_seg(p0, q0, q1), pt_seg(p1, q0, q1), pt_seg(q0, p0, p1), pt_seg(q1, p0, p1))
        u, v, w = p1 - p0, q1 - q0, q0 - p0
        m = np.cross(u, v)
        mm = m @ m
        if mm > 0:
            s, k = np.cross(w, v) @ m / mm, np.cross(w, u) @ m / mm
            if 0 <= s <= 1 and 0 <= k <= 1:
                best = min(best, abs(w @ m) / np.sqrt(mm))
        return best

    return min([pt_tri(P), pt_tri(R)] + [seg_seg(P, R, u, v) for u, v in ((A, B), (B, C), (C, A))])


def main():
    d = np.load(sys.argv[1])
    q, tris, edges, layer = d["q"], d["tris"], d["edges"], int(d["nv_layer"])
    first = first_swept = None
    for s in range(len(q)):
        h = crossings(q[s], edges, tris)
        sw = swept(q[s - 1], q[s], tris, edges, layer) if s else {"vt": [], "ee": []}
        print(f"search {s}: {len(h)} edges crossing a triangle; since the previous search, {len(sw['vt'])} VT and "
              f"{len(sw['ee'])} EE sign changes between the sheets")
        if (sw["vt"] or sw["ee"]) and first_swept is None:
            first_swept = s
            for kind, rows in sw.items():
                if rows:
                    a, b, t = rows[0]
                    print(f"  first swept {kind}: ({a}, {b}) at t = {t:.3f} of the interval")
        if h and first is None:
            first = s
            e, t = h[0]
            ev, tv = edges[e], tris[t]
            side = lambda v: "A" if v < layer else "B"  # noqa: E731
            print(f"  first: edge {e} {tuple(int(x) for x in ev)} on {side(ev[0])} through triangle {t} "
                  f"{tuple(int(x) for x in tv)} on {side(tv[0])}")
            if s:
                print(f"  distance at search {s - 1}: {seg_tri_distance(q[s - 1], ev, tv) * 1e3:.3f} mm")
            cross = sum(side(edges[e][0]) != side(tris[t][0]) for e, t in h)
            print(f"  {cross} of {len(h)} crossings are between the two sheets")
    if first is None and first_swept is None:
        print("no crossings")


if __name__ == "__main__":
    main()
